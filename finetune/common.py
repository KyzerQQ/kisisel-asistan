"""Shared training helpers: config, chat-template tokenization with assistant-only labels."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

IGNORE_INDEX = -100
HERE = Path(__file__).resolve().parent


@dataclass
class TrainConfig:
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    train_file: str = "finetune/data/train.jsonl"
    val_file: str = "finetune/data/val.jsonl"
    output_dir: str = "finetune/out/asistan-qlora"
    max_length: int = 1024
    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    # optimisation
    epochs: float = 3.0
    batch_size: int = 4
    grad_accum: int = 4
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    scheduler: str = "cosine"
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    optim: str = "paged_adamw_8bit"
    # memory
    load_in_4bit: bool = True
    gradient_checkpointing: bool = True
    # bookkeeping
    seed: int = 42
    logging_steps: int = 5
    eval_steps: int = 20
    max_steps: int = -1

    @classmethod
    def load(cls, path: str | Path | None, **overrides) -> "TrainConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
        data = {k: v for k, v in data.items() if not k.startswith("_")}
        data.update({k: v for k, v in overrides.items() if v is not None})
        known = set(cls.__dataclass_fields__)
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def prompt_messages(row: dict) -> list[dict]:
    """The messages a model sees at eval time: everything before the final assistant turn."""
    msgs = row["messages"]
    return msgs[:-1] if msgs and msgs[-1]["role"] == "assistant" else msgs


def assistant_spans(tokenizer, messages: list[dict]) -> tuple[str, list[tuple[int, int]]]:
    """Render a chat and return (text, [(start, end) character spans of assistant replies]).

    Each span starts after the assistant header the template adds (so the model is not trained to
    write "<|im_start|>assistant") and ends after the end-of-turn token (so it *is* trained to stop).
    This relies on the template being prefix-stable, which ChatML (Qwen) and Llama-3 templates are;
    ``tokenize_chat`` checks it and fails loudly if not.
    """
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    spans = []
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        before = tokenizer.apply_chat_template(messages[:i], tokenize=False, add_generation_prompt=True)
        upto = tokenizer.apply_chat_template(messages[: i + 1], tokenize=False)
        if not text.startswith(upto) or not upto.startswith(before):
            raise ValueError("chat template is not prefix-stable; assistant-only masking would be wrong")
        spans.append((len(before), len(upto)))
    return text, spans


def tokenize_chat(tokenizer, messages: list[dict], max_length: int) -> dict:
    """input_ids + labels where only assistant tokens are learned (everything else is -100)."""
    text, spans = assistant_spans(tokenizer, messages)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=True,
                    max_length=max_length)
    labels = []
    for tok_id, (start, end) in zip(enc["input_ids"], enc["offset_mapping"]):
        inside = any(s <= start < e for s, e in spans) and end > start
        labels.append(tok_id if inside else IGNORE_INDEX)
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels}


class Collator:
    """Right-pads a batch; padded label positions are ignored by the loss."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features: list[dict]):
        import torch

        width = max(len(f["input_ids"]) for f in features)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for f in features:
            pad = width - len(f["input_ids"])
            batch["input_ids"].append(f["input_ids"] + [self.pad_id] * pad)
            batch["attention_mask"].append(f["attention_mask"] + [0] * pad)
            batch["labels"].append(f["labels"] + [IGNORE_INDEX] * pad)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}
