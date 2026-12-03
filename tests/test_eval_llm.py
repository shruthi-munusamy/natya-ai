import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_llm  # noqa: E402


def test_split_sentences_handles_plain_prose():
    text = "Pataka raised high suggests a cloud. It may also mean a forest! Is it a river? Yes."
    assert eval_llm.split_sentences(text) == [
        "Pataka raised high suggests a cloud.",
        "It may also mean a forest!",
        "Is it a river?",
        "Yes.",
    ]


def test_split_sentences_keeps_closing_quotes_with_sentence():
    assert eval_llm.split_sentences('It means "no." Then it shifts.') == [
        'It means "no."', "Then it shifts.",
    ]


class _FakeJudge:
    def __init__(self, reply):
        self.reply = reply
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **kwargs):
        self.kwargs = kwargs
        msg = SimpleNamespace(content=json.dumps(self.reply))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def test_judge_maps_canonical_indices_and_flags_unknowns():
    meanings = ["cloud", "forest"]
    sentences = ["It shows a cloud.", "It summons Indra.", "The hand is flat."]
    client = _FakeJudge({"sentences": [
        {"i": 1, "meanings": [{"text": "cloud", "canonical": 1}]},
        {"i": 2, "meanings": [{"text": "Indra", "canonical": None}]},
        {"i": 3, "meanings": []},
    ]})
    out = asyncio.run(eval_llm.judge_sentences(client, "Pataka", None, meanings, sentences))
    assert [s["sentence"] for s in out] == sentences
    assert out[0]["claims"] == [{"text": "cloud", "canonical": "cloud"}]
    assert out[1]["claims"] == [{"text": "Indra", "canonical": None}]
    assert out[2]["claims"] == []
    assert client.kwargs["model"] == eval_llm.JUDGE_MODEL
    assert client.kwargs["temperature"] == 0


def test_judge_treats_out_of_range_index_as_unsupported():
    client = _FakeJudge({"sentences": [{"i": 1, "meanings": [{"text": "x", "canonical": 9}]}]})
    out = asyncio.run(eval_llm.judge_sentences(client, "Pataka", None, ["cloud"], ["It is x."]))
    assert out[0]["claims"][0]["canonical"] is None


def test_no_markdown_needed_to_detect_claims():
    # The old check only looked inside **bold** spans, so plain prose was never flagged.
    client = _FakeJudge({"sentences": [{"i": 1, "meanings": [{"text": "a sword", "canonical": None}]}]})
    out = asyncio.run(eval_llm.judge_sentences(client, "Pataka", None, ["cloud"], ["Pataka depicts a sword."]))
    assert out[0]["claims"][0]["canonical"] is None
