"""End-to-end check of the training code on CPU with a tiny random model (no downloads).

Skipped when the training extras are not installed. Proves the plumbing: label masking, LoRA
training steps, adapter save, merge, and (when LLAMA_CPP points to a llama.cpp checkout) GGUF.
"""

import json
import os
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("sentencepiece")

from finetune import common, export, make_tiny_model, train  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    out = tmp_path_factory.mktemp("tiny")
    assert make_tiny_model.main(["--out", str(out), "--vocab", "1200"]) == 0
    return out


def test_only_assistant_tokens_are_labelled(tiny):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tiny)
    msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "not al: süt"},
            {"role": "assistant", "content": '{"tool": "add_note", "args": {"text": "süt"}}'},
            {"role": "user", "content": "TOOL RESULT add_note:\nsaved note #3"},
            {"role": "assistant", "content": "Not aldım (#3)."}]
    enc = common.tokenize_chat(tok, msgs, 2048)
    learned = tok.decode([i for i, l in zip(enc["input_ids"], enc["labels"]) if l != common.IGNORE_INDEX])
    assert "add_note" in learned and "Not aldım" in learned and "<|im_end|>" in learned
    assert "SYS" not in learned and "süt\n" not in learned.split("add_note")[0] and "TOOL RESULT" not in learned
    assert "assistant" not in learned  # the role header is context, not a target


def test_train_merge_export(tiny, tmp_path):
    out = tmp_path / "run"
    assert train.main(["--dry-run", "--base-model", str(tiny), "--output-dir", str(out),
                       "--config", str(ROOT / "finetune/configs/qlora-rtx3060.json"),
                       "--train-file", str(ROOT / "finetune/data/train.jsonl"),
                       "--val-file", str(ROOT / "finetune/data/val.jsonl")]) == 0
    report = json.loads((out / "train_report.json").read_text())
    assert report["trainable_params"] > 0 and (out / "adapter" / "adapter_model.safetensors").exists()

    merged = export.merge(str(tiny), str(out / "adapter"), tmp_path / "export")
    assert (merged / "model.safetensors").exists()

    llama_cpp = os.environ.get("LLAMA_CPP")
    if llama_cpp:
        gguf = export.to_gguf(merged, tmp_path / "export", Path(llama_cpp), "Q8_0")
        assert gguf.stat().st_size > 0


def test_config_rejects_unknown_keys(tmp_path):
    bad = tmp_path / "c.json"
    bad.write_text('{"lora_rank": 8}')
    with pytest.raises(ValueError, match="unknown config keys"):
        common.TrainConfig.load(bad)
