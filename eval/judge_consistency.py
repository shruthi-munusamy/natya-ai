"""How consistent is the LLM judge in scripts/eval_llm.py?

Re-judges the answers already saved in eval/llm_faithfulness.json (no new
generation) three times with the same judge, prompt and temperature 0, and
reports for each arm how much the non-canonical rates move across runs, plus
how often a single answer's verdict flips. The grounded and contextual
metrics are lexical and deterministic, so they don't vary. Run from the repo
root (requires GROQ_API_KEY; about 40 minutes on the free tier's rate limit):
    python eval/judge_consistency.py
"""
import asyncio
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_llm  # noqa: E402
from src.llm.interpreter import ViniyogaInterpreter  # noqa: E402

IN_PATH = Path("eval/llm_faithfulness.json")
OUT_PATH = Path("eval/judge_consistency.json")
N_RUNS = 3


async def judge_with_patience(client, mudra, context, meanings, sentences):
    # eval_llm already backs off on rate limits; on top of that, wait out a
    # longer outage instead of losing the run.
    for attempt in range(5):
        try:
            return await eval_llm.judge_sentences(client, mudra, context, meanings, sentences)
        except Exception:
            if attempt == 4:
                raise
            await asyncio.sleep(90)


async def main():
    saved = json.load(open(IN_PATH))
    kb = json.load(open(eval_llm.KB_PATH))
    client = ViniyogaInterpreter().client

    runs = []
    for run in range(N_RUNS):
        verdicts = {"rag": [], "no_rag": []}
        claims = {"rag": [0, 0], "no_rag": [0, 0]}  # [unsupported, total]
        for case in saved["cases"]:
            meanings = [v["meaning"] for v in kb["mudras"][case["mudra"]]["viniyogas"]]
            for arm in ("rag", "no_rag"):
                sentences = eval_llm.split_sentences(case[arm]["text"])
                judged = await judge_with_patience(client, case["mudra"], case["context"],
                                                   meanings, sentences)
                cs = [c for s in judged for c in s["claims"]]
                bad = sum(c["canonical"] is None for c in cs)
                verdicts[arm].append(bad > 0)
                claims[arm][0] += bad
                claims[arm][1] += len(cs)
        runs.append({"verdicts": verdicts, "claims": claims})
        print(f"run {run + 1}: " + "  ".join(
            f"{arm} hallucination={sum(v) / len(v):.0%} claims={claims[arm][0]}/{claims[arm][1]}"
            for arm, v in verdicts.items()), flush=True)

    summary = {}
    for arm in ("rag", "no_rag"):
        rates = [sum(r["verdicts"][arm]) / len(r["verdicts"][arm]) for r in runs]
        claim_rates = [r["claims"][arm][0] / r["claims"][arm][1] if r["claims"][arm][1] else 0.0
                       for r in runs]
        per_answer = list(zip(*(r["verdicts"][arm] for r in runs)))
        summary[arm] = {
            "hallucination_rate_runs": rates,
            "hallucination_rate_mean": statistics.mean(rates),
            "hallucination_rate_sd": statistics.stdev(rates),
            "unsupported_claim_rate_runs": claim_rates,
            "unsupported_claim_rate_mean": statistics.mean(claim_rates),
            "unsupported_claim_rate_sd": statistics.stdev(claim_rates),
            "n_claims_runs": [r["claims"][arm][1] for r in runs],
            "answers_with_same_verdict_every_run": sum(len(set(v)) == 1 for v in per_answer),
            "n_answers": len(per_answer),
            "committed_run_hallucination_rate": saved["summary"][arm]["hallucination_rate"],
        }
    out = {"judge_model": eval_llm.JUDGE_MODEL, "n_runs": N_RUNS,
           "source": str(IN_PATH), "summary": summary}
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
