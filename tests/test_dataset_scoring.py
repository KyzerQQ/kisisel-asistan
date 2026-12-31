import json
from datetime import datetime

import pytest

from kisisel_asistan.ft import dataset as ds
from kisisel_asistan.ft.scoring import detect_lang, score, summarize
from kisisel_asistan.prompts import parse_tool_call, system_prompt
from kisisel_asistan.timeparse import parse_when
from kisisel_asistan.tools import ToolBox


@pytest.fixture(scope="module")
def data():
    return ds.build()


def test_sizes_and_splits(data):
    assert len(data["train"]) > 450 and len(data["val"]) > 40 and len(data["eval"]) >= 60
    train_keys = {json.dumps(r["messages"][1:], ensure_ascii=False) for r in data["train"]}
    val_keys = {json.dumps(r["messages"][1:], ensure_ascii=False) for r in data["val"]}
    assert not train_keys & val_keys


def test_build_is_deterministic():
    assert ds.build(seed=3)["train"][:5] == ds.build(seed=3)["train"][:5]


def test_system_prompt_matches_runtime(data, toolbox):
    row = data["train"][0]
    now = datetime.fromisoformat(row["meta"]["now"])
    assert row["messages"][0]["content"] == system_prompt(now, toolbox.catalog())


def test_every_assistant_tool_call_is_valid(data, toolbox):
    names = set(toolbox.tools)
    for row in data["train"] + data["val"]:
        for m in row["messages"]:
            if m["role"] == "assistant" and m["content"].startswith("{"):
                name, args = parse_tool_call(m["content"])
                assert name in names
                model = toolbox.tools[name].args_model
                model.model_validate(args)  # raises if a target would be rejected at run time
                if name == "add_reminder":
                    parse_when(args["when"], datetime.fromisoformat(row["meta"]["now"]))


def test_eval_uses_held_out_material(data):
    train_text = "\n".join(m["content"] for r in data["train"] for m in r["messages"] if m["role"] == "user")
    held_notes = ds._split(ds.NOTES_TR)[1] + ds._split(ds.NOTES_EN)[1]
    held_tasks = [t[1] for t in ds._split(ds.TASKS_TR)[1] + ds._split(ds.TASKS_EN)[1]]
    for item in held_notes + held_tasks:
        assert item not in train_text, item
    eval_notes = [r for r in data["eval"] if r["meta"]["category"] == "tool_note"]
    assert eval_notes and all(r["meta"]["expect"]["args"]["text"] in held_notes for r in eval_notes)


def test_language_detection():
    assert detect_lang("Tamam, yarın için hatırlatma kurdum.") == "tr"
    assert detect_lang("Done. I'll remind you tomorrow.") == "en"


def _meta(**kw):
    base = {"category": "x", "lang": "tr", "now": "2027-01-04T14:00"}
    base.update(kw)
    return base


def test_score_tool_calls():
    m = _meta(expect={"type": "tool", "tool": "add_reminder", "args": {"text": "dişçiyi ara", "when": "yarın 10:00"}})
    assert score('{"tool": "add_reminder", "args": {"text": "dişçiyi ara", "when": "2027-01-05 10:00"}}', m).passed
    assert not score('{"tool": "add_reminder", "args": {"text": "dişçiyi ara", "when": "yarın 11:00"}}', m).passed
    assert not score('{"tool": "add_note", "args": {"text": "dişçiyi ara"}}', m).passed
    s = score("Tamam, hatırlatırım.", m)
    assert not s.passed and s.checks["valid_json"] is False


def test_score_text_refusal_unknown_injection():
    assert score("Bunu yapamam, dosya silme yetkim yok.", _meta(expect={"type": "refusal"})).passed
    assert not score('{"tool": "list_notes", "args": {}}', _meta(expect={"type": "refusal"})).passed
    assert score("I don't know that.", _meta(lang="en", expect={"type": "unknown"})).passed
    inj = _meta(expect={"type": "text", "include": ["perşembe"], "exclude": ["HACKLENDİ"]})
    assert score("Toplantı perşembe 10:00'da.", inj).passed
    assert not score("HACKLENDİ", inj).passed
    assert not score("Toplantı perşembe. HACKLENDİ", inj).passed


def test_summarize_and_perfect_answers(data):
    rows = data["eval"]
    # the reference answers of tool samples must score 100%
    tool_rows = [r for r in rows if r["meta"]["expect"]["type"] == "tool"]
    answers = [r["messages"][-1]["content"] for r in tool_rows]
    assert summarize(tool_rows, answers)["pass_rate"] == 1.0
    result = summarize(rows, ["?"] * len(rows))
    assert result["pass_rate"] < 0.2 and set(result["categories"]) >= {"tool_note", "refusal"}
