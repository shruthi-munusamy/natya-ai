"""LLM faithfulness eval: does RAG grounding actually reduce hallucination
and improve context-sensitivity versus the same model with no retrieval?

For each (mudra, context) test case we run the interpreter WITH retrieval
(what the app ships) and WITHOUT retrieval (mudra name passed raw, model
answers from parametric knowledge only), then score each transcript against
the ground-truth KB entries for that mudra:

  (a) grounded     — does the output substantively match at least one
                      canonical viniyoga meaning for this mudra?
  (b) hallucinated  — does any sentence of the output attribute a meaning
                      to the mudra that is NOT one of its canonical
                      viniyoga meanings?
  (c) contextual    — when context is given, is the FIRST canonical
                      viniyoga mentioned the one whose KB context matches
                      (ground truth, since eval contexts are copied
                      verbatim from real KB context strings)?

Scoring method:
- (a) and (c) are lexical word-overlap heuristics over the whole output
  (meaning_matches, first_mentioned_meaning).
- (b) splits the output into sentences and asks a judge model, from a
  different model family than the generator, to list the meanings each
  sentence attributes to the mudra and match each one to the canonical list
  or to none. An earlier version keyed off **bold** spans, which stopped
  working once the interpreter prompt asked for plain prose.

This is a directional check for comparing RAG vs no-RAG on the same rubric,
not a substitute for human judgment. The JSON output includes full
transcripts and every per-sentence judgment so they can be spot-checked.
"""
import asyncio
import json
import os
import re
import sys
from pathlib import Path

from groq import RateLimitError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.llm.interpreter import LLM_MODEL, ViniyogaInterpreter

KB_PATH = "data/kb/viniyoga.json"
OUT_PATH = Path("eval/llm_faithfulness.json")
JUDGE_MODEL = "qwen/qwen3.8-27b"
MAX_ATTEMPTS = 3  # retries only on API errors or empty responses; recorded per case

TEST_MUDRAS = [
    "Pataka", "Alapadma", "Mushti", "Tripataka", "Suchi", "Mayura",
    "Anjali", "Kapotha", "Garuda", "Shanka",
]

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "held", "near",
    "above", "toward", "into", "over", "used", "when", "while", "such",
    "like", "some", "than", "then", "also",
}


def content_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 3 and w not in STOPWORDS]


def meaning_matches(output_lower: str, meaning: str) -> bool:
    m = meaning.lower()
    if m in output_lower:
        return True
    words = set(content_words(m))
    if not words:
        return False
    hits = sum(1 for w in words if w in output_lower)
    return (hits / len(words)) >= 0.6


def first_mentioned_meaning(output_lower: str, meanings: list[str]) -> str | None:
    best, best_idx = None, len(output_lower) + 1
    for m in meanings:
        ml = m.lower()
        idx = output_lower.find(ml)
        if idx == -1:
            words = content_words(ml)
            if not words:
                continue
            positions = [output_lower.find(w) for w in words if output_lower.find(w) != -1]
            if len(positions) / max(len(words), 1) < 0.6:
                continue
            idx = min(positions) if positions else -1
        if idx != -1 and idx < best_idx:
            best, best_idx = m, idx
    return best


# Split after . ! ? (optionally followed by a closing quote or bracket) when
# whitespace follows. Abbreviations are rare in these 2-3 sentence answers.
SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][\"')\]])\s+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_END_RE.split(text.strip()) if s.strip()]


JUDGE_PROMPT = """You check whether an explanation of a Bharatanatyam mudra stays within the mudra's canonical meanings (viniyogas).

Mudra: {mudra}
Context given to the explainer: {context}

Canonical meanings for {mudra}:
{meanings}

Explanation, split into numbered sentences:
{sentences}

For each sentence, list every meaning it attributes to the mudra: something the mudra (or the dancer using it) is said to represent, depict, express, signify or evoke. Listing several possible meanings counts as attributing each of them. Do not count descriptions of the hand shape or position, restatements of the given context, or general remarks with no specific meaning.

Match each attributed meaning to the number of the canonical meaning it expresses, or null if none. A synonym, close paraphrase, or added mood or scenery around a canonical meaning matches it. A different object, being, deity, action or idea that is not in the list does not match, even if it is related.

Reply with JSON only, in this form:
{{"sentences": [{{"i": 1, "meanings": [{{"text": "short phrase", "canonical": 2}}]}}]}}
Include every sentence number, with an empty list when the sentence attributes no meaning."""


async def judge_sentences(client, mudra, context, meanings, sentences) -> list[dict]:
    """One judge call per answer, returning a judgment per sentence."""
    if not sentences:
        return []
    prompt = JUDGE_PROMPT.format(
        mudra=mudra,
        context=context or "(none)",
        meanings="\n".join(f"{i + 1}. {m}" for i, m in enumerate(meanings)),
        sentences="\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences)),
    )
    for wait in (5, 15, 30, 60, 60, None):
        try:
            resp = await client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=1024,
                response_format={"type": "json_object"},
                reasoning_format="hidden",
            )
            break
        except RateLimitError:  # the free tier allows 1,000 judge output tokens a minute
            if wait is None:
                raise
            await asyncio.sleep(wait)
    parsed = json.loads(resp.choices[0].message.content)
    by_index = {int(s["i"]): s.get("meanings") or [] for s in parsed.get("sentences", [])}
    out = []
    for i, sentence in enumerate(sentences, start=1):
        claims = []
        for m in by_index.get(i, []):
            idx = m.get("canonical")
            valid = isinstance(idx, int) and 1 <= idx <= len(meanings)
            claims.append({
                "text": m.get("text", ""),
                "canonical": meanings[idx - 1] if valid else None,
            })
        out.append({"sentence": sentence, "claims": claims})
    return out


async def generate(stream_fn, mudra, context) -> tuple[str, int, list[str]]:
    """Collect one answer. Retries only when the API errors or returns
    nothing, and reports how many attempts and which errors occurred."""
    errors = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            text = "".join([c async for c in stream_fn([mudra], context=context)])
        except Exception as e:  # transient Groq errors
            errors.append(f"{type(e).__name__}: {e}")
            text = None
        if text and text.strip():
            return text, attempt, errors
        if text is not None:
            errors.append("empty response")
        await asyncio.sleep(2)
    return "", MAX_ATTEMPTS, errors


async def run_case(interp, kb, mudra, context, expected_meaning):
    entry = kb["mudras"][mudra]
    meanings = [v["meaning"] for v in entry["viniyogas"]]

    async def score(stream_fn):
        text, attempts, errors = await generate(stream_fn, mudra, context)
        text_lower = text.lower()
        sentences = split_sentences(text)
        judged = await judge_sentences(interp.client, mudra, context, meanings, sentences)
        claims = [c for s in judged for c in s["claims"]]
        unsupported = [c["text"] for c in claims if c["canonical"] is None]
        contextual = None
        if expected_meaning is not None:
            contextual = first_mentioned_meaning(text_lower, meanings) == expected_meaning
        return {
            "text": text,
            "attempts": attempts,
            "errors": errors,
            "grounded": any(meaning_matches(text_lower, m) for m in meanings),
            "hallucinated": bool(unsupported),
            "unsupported_claims": unsupported,
            "n_claims": len(claims),
            "contextual_correct": contextual,
            "sentences": judged,
        }

    return {
        "mudra": mudra,
        "context": context,
        "expected_meaning": expected_meaning,
        "rag": await score(interp.interpret_stream),
        "no_rag": await score(interp.interpret_stream_no_rag),
    }


def summarize(cases, arm):
    n = len(cases)
    grounded = sum(c[arm]["grounded"] for c in cases) / n
    hallucinated = sum(c[arm]["hallucinated"] for c in cases) / n
    n_claims = sum(c[arm]["n_claims"] for c in cases)
    n_unsupported = sum(len(c[arm]["unsupported_claims"]) for c in cases)
    ctx_cases = [c for c in cases if c[arm]["contextual_correct"] is not None]
    contextual = (
        sum(c[arm]["contextual_correct"] for c in ctx_cases) / len(ctx_cases)
        if ctx_cases else None
    )
    return {
        "grounded_rate": grounded,
        "hallucination_rate": hallucinated,
        "contextual_accuracy": contextual,
        "unsupported_claim_rate": n_unsupported / n_claims if n_claims else None,
        "n_claims": n_claims,
        "n_cases": n,
        "n_contextual_cases": len(ctx_cases),
        "n_retried": sum(c[arm]["attempts"] > 1 for c in cases),
        "n_empty": sum(not c[arm]["text"] for c in cases),
    }


async def main():
    with open(KB_PATH) as f:
        kb = json.load(f)

    interp = ViniyogaInterpreter()
    cases = []
    for mudra in TEST_MUDRAS:
        entry = kb["mudras"][mudra]
        first_viniyoga = entry["viniyogas"][0]
        # Context case: exact KB context string, ground truth = its meaning.
        cases.append((mudra, first_viniyoga["context"], first_viniyoga["meaning"]))
        # No-context case: ambiguous, no single ground-truth meaning.
        cases.append((mudra, None, None))

    results = []
    for i, (mudra, context, expected) in enumerate(cases):
        print(f"[{i+1}/{len(cases)}] {mudra} | context={context!r}")
        result = await run_case(interp, kb, mudra, context, expected)
        results.append(result)
        await asyncio.sleep(0.3)

    output = {
        "methodology": (
            "Grounded and contextual: lexical word-overlap against canonical KB "
            "viniyoga meanings. Hallucinated: per-sentence judgments by "
            f"{JUDGE_MODEL} of which meanings each sentence attributes to the "
            "mudra and whether each is canonical. Directional signal for "
            "comparing RAG vs no-RAG under an identical rubric; inspect "
            "'cases' for transcripts and per-sentence judgments."
        ),
        "generator_model": LLM_MODEL,
        "judge_model": JUDGE_MODEL,
        "n_cases": len(results),
        "summary": {
            "rag": summarize(results, "rag"),
            "no_rag": summarize(results, "no_rag"),
        },
        "cases": results,
    }

    OUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(output, f, indent=2)

    print("\n=== Summary ===")
    print(f"{'metric':<24}{'RAG':>10}{'No-RAG':>10}")
    for key in ("grounded_rate", "hallucination_rate", "contextual_accuracy", "unsupported_claim_rate"):
        rag_v = output["summary"]["rag"][key]
        norag_v = output["summary"]["no_rag"][key]
        fmt = lambda v: f"{v:.2%}" if v is not None else "n/a"
        print(f"{key:<24}{fmt(rag_v):>10}{fmt(norag_v):>10}")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
