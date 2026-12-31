"""Generate answers for the held-out eval set and compare two models.

1) Generate answers (greedy, so runs are repeatable):
    # Hugging Face (base, or base + LoRA adapter), GPU or CPU
    python finetune/evaluate.py generate --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --out finetune/out/answers-base.jsonl
    python finetune/evaluate.py generate --backend hf --model Qwen/Qwen2.5-1.5B-Instruct \
        --adapter finetune/out/asistan-qlora/adapter --out finetune/out/answers-tuned.jsonl
    # or through Ollama, after export (same quantization for both = fair comparison)
    python finetune/evaluate.py generate --backend ollama --model qwen2.5:1.5b --out finetune/out/answers-base.jsonl
    python finetune/evaluate.py generate --backend ollama --model asistan-tuned --out finetune/out/answers-tuned.jsonl

2) Score and compare:
    python finetune/evaluate.py compare --base finetune/out/answers-base.jsonl \
        --tuned finetune/out/answers-tuned.jsonl --report finetune/out/eval-report.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from finetune.common import prompt_messages, read_jsonl  # noqa: E402
from kisisel_asistan.ft.scoring import compare_markdown, score, summarize  # noqa: E402


class HFGenerator:
    def __init__(self, model: str, adapter: str | None, max_new_tokens: int, load_in_4bit: bool):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        cuda = torch.cuda.is_available()
        self.tok = AutoTokenizer.from_pretrained(adapter or model)
        kwargs: dict = {}
        if cuda:
            kwargs["device_map"] = {"": 0}
            kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            if load_in_4bit:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=kwargs["dtype"])
        self.model = AutoModelForCausalLM.from_pretrained(model, **kwargs)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.name = f"{model}+{Path(adapter).name}" if adapter else model

    def __call__(self, messages: list[dict]) -> str:
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True)
        ids = {k: v.to(self.model.device) for k, v in ids.items()}
        eos = [i for i in {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")} if isinstance(i, int)]
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False, eos_token_id=eos,
                                      pad_token_id=self.tok.pad_token_id or eos[0])
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class OllamaGenerator:
    def __init__(self, model: str, url: str, max_new_tokens: int):
        import httpx

        self.client = httpx.Client(timeout=300)
        self.url, self.name, self.max_new_tokens = url.rstrip("/"), model, max_new_tokens

    def __call__(self, messages: list[dict]) -> str:
        resp = self.client.post(f"{self.url}/api/chat", json={
            "model": self.name, "messages": messages, "stream": False,
            "options": {"temperature": 0, "seed": 0, "num_predict": self.max_new_tokens}})
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


def generate(args) -> int:
    rows = read_jsonl(args.data)
    if args.limit:
        rows = rows[: args.limit]
    if args.backend == "hf":
        gen = HFGenerator(args.model, args.adapter, args.max_new_tokens, args.load_in_4bit)
    else:
        gen = OllamaGenerator(args.model, args.ollama_url, args.max_new_tokens)
    answers, started = [], time.time()
    for i, row in enumerate(rows, 1):
        answers.append(gen(prompt_messages(row)))
        ok = score(answers[-1], row["meta"]).passed
        print(f"[{i}/{len(rows)}] {row['meta']['category']:<22} {'pass' if ok else 'FAIL'}  {answers[-1][:70]!r}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": gen.name, "data": str(args.data), "answers": answers,
                               "seconds": round(time.time() - started, 1)}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    result = summarize(rows, answers)
    print(f"{gen.name}: pass rate {result['pass_rate']:.0%} on {result['n']} samples -> {out}")
    return 0


def compare(args) -> int:
    base, tuned = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (args.base, args.tuned))
    rows = read_jsonl(args.data)[: len(base["answers"])]
    sb, st = summarize(rows, base["answers"]), summarize(rows, tuned["answers"])
    examples = []
    for row, a, b, db, dt in zip(rows, base["answers"], tuned["answers"], sb["details"], st["details"]):
        if db["passed"] != dt["passed"] and len(examples) < args.examples:
            prompt = next(m["content"] for m in reversed(prompt_messages(row)) if m["role"] == "user")
            examples.append({"category": row["meta"]["category"], "prompt": prompt[:200].replace("\n", " "),
                             "base": a.replace("\n", " "), "tuned": b.replace("\n", " "),
                             "base_pass": db["passed"], "tuned_pass": dt["passed"]})
    report = compare_markdown(base["model"], sb, tuned["model"], st, examples)
    if args.report:
        Path(args.report).write_text(report, encoding="utf-8")
        Path(args.report).with_suffix(".json").write_text(
            json.dumps({"base": {k: v for k, v in sb.items() if k != "details"},
                        "tuned": {k: v for k, v in st.items() if k != "details"}}, indent=2), encoding="utf-8")
    print(report)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--backend", choices=["hf", "ollama"], required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--adapter")
    g.add_argument("--data", default=str(ROOT / "finetune" / "data" / "eval.jsonl"))
    g.add_argument("--out", required=True)
    g.add_argument("--limit", type=int)
    g.add_argument("--max-new-tokens", type=int, default=160)
    g.add_argument("--load-in-4bit", action="store_true", help="hf backend on GPU: load the base in 4-bit")
    g.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    c = sub.add_parser("compare")
    c.add_argument("--base", required=True)
    c.add_argument("--tuned", required=True)
    c.add_argument("--data", default=str(ROOT / "finetune" / "data" / "eval.jsonl"))
    c.add_argument("--report")
    c.add_argument("--examples", type=int, default=6)
    args = p.parse_args(argv)
    return generate(args) if args.cmd == "generate" else compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
