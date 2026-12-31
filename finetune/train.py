"""QLoRA fine-tuning of a small instruct model for the assistant.

GPU (RTX 3060 12 GB):
    python finetune/train.py --config finetune/configs/qlora-rtx3060.json

CPU smoke test (no GPU, no download; uses the tiny random model from make_tiny_model.py):
    python finetune/train.py --config finetune/configs/qlora-rtx3060.json --dry-run \
        --base-model finetune/out/tiny-model --output-dir finetune/out/dry-run

Uses plain transformers + PEFT (+ bitsandbytes for 4-bit). No TRL, so there are fewer moving
APIs; the only custom part is the label mask (assistant tokens only, see common.py).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finetune.common import Collator, TrainConfig, read_jsonl, tokenize_chat  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="finetune/configs/qlora-rtx3060.json")
    p.add_argument("--base-model")
    p.add_argument("--output-dir")
    p.add_argument("--train-file")
    p.add_argument("--val-file")
    p.add_argument("--epochs", type=float)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--learning-rate", type=float)
    p.add_argument("--dry-run", action="store_true",
                   help="CPU, full precision, 3 steps, tiny batches: checks the whole pipeline in a minute")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = TrainConfig.load(args.config, base_model=args.base_model, output_dir=args.output_dir,
                           train_file=args.train_file, val_file=args.val_file, epochs=args.epochs,
                           max_steps=args.max_steps, learning_rate=args.learning_rate)

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    set_seed(cfg.seed)
    cuda = torch.cuda.is_available()
    if args.dry_run:
        cfg.load_in_4bit, cfg.optim, cfg.batch_size, cfg.grad_accum = False, "adamw_torch", 2, 1
        cfg.max_steps = cfg.max_steps if cfg.max_steps > 0 else 3
        cfg.logging_steps, cfg.eval_steps, cfg.gradient_checkpointing = 1, 2, False
    elif not cuda:
        print("No CUDA GPU found. Use --dry-run for a CPU check, or see EVDE-DENE.md for the GPU setup.")
        return 2

    bf16 = cuda and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16 else torch.float16
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model_kwargs: dict = {}
    if cfg.load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype)
        model_kwargs["device_map"] = {"": 0}
        model_kwargs["dtype"] = compute_dtype
    elif cuda and not args.dry_run:
        model_kwargs["dtype"] = compute_dtype
        model_kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **model_kwargs)
    model.config.use_cache = False
    if cfg.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.gradient_checkpointing)
    elif cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    present = {name.split(".")[-1] for name, _ in model.named_modules()}
    targets = [m for m in cfg.target_modules if m in present]
    if not targets:
        raise SystemExit(f"none of {cfg.target_modules} exist in this model")
    lora = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules=targets, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)  targets={targets}")

    def encode(path):
        rows = read_jsonl(path)
        data = [tokenize_chat(tok, r["messages"], cfg.max_length) for r in rows]
        clipped = sum(len(d["input_ids"]) >= cfg.max_length for d in data)
        data = [d for d in data if any(l != -100 for l in d["labels"])]
        lengths = sorted(len(d["input_ids"]) for d in data)
        print(f"{path}: {len(data)} samples, tokens median {lengths[len(lengths) // 2]}, max {lengths[-1]}, "
              f"clipped {clipped}")
        return data

    train_data, val_data = encode(cfg.train_file), encode(cfg.val_file)
    if args.dry_run:
        train_data, val_data = train_data[: max(8, cfg.max_steps * 2)], val_data[:16]

    steps_per_epoch = math.ceil(len(train_data) / (cfg.batch_size * cfg.grad_accum))
    total_steps = cfg.max_steps if cfg.max_steps > 0 else math.ceil(steps_per_epoch * cfg.epochs)
    warmup_steps = max(1, round(total_steps * cfg.warmup_ratio))  # an int works on every transformers version
    print(f"steps/epoch: {steps_per_epoch}, total: {total_steps}, warmup: {warmup_steps}")

    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"), per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size, gradient_accumulation_steps=cfg.grad_accum,
        num_train_epochs=cfg.epochs, max_steps=cfg.max_steps, learning_rate=cfg.learning_rate,
        lr_scheduler_type=cfg.scheduler, warmup_steps=warmup_steps, weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm, optim=cfg.optim, logging_steps=cfg.logging_steps,
        eval_strategy="steps", eval_steps=cfg.eval_steps, save_strategy="no", bf16=bf16,
        fp16=cuda and not bf16 and not args.dry_run, report_to=[], seed=cfg.seed,
        remove_unused_columns=False, use_cpu=args.dry_run or not cuda,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_data, eval_dataset=val_data,
                      data_collator=Collator(tok.pad_token_id))
    started = time.time()
    trainer.train()
    metrics = trainer.evaluate()
    elapsed = time.time() - started

    adapter_dir = out / "adapter"
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0
    report = {"config": cfg.to_dict(), "eval": metrics, "seconds": round(elapsed, 1),
              "peak_vram_gib": round(peak, 2), "trainable_params": trainable,
              "log": [r for r in trainer.state.log_history if "loss" in r or "eval_loss" in r]}
    (out / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"done in {elapsed:.0f}s, eval_loss={metrics.get('eval_loss'):.4f}, peak VRAM {peak:.1f} GiB")
    print(f"adapter saved to {adapter_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
