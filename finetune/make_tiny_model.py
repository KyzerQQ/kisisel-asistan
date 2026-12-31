"""Create a tiny, randomly initialised Llama-style model with a ChatML template, offline.

It is useless as a model; it exists so the whole pipeline (tokenize -> LoRA train -> merge ->
GGUF -> eval) can be exercised on a laptop CPU in about a minute without downloading anything.

    python finetune/make_tiny_model.py --out finetune/out/tiny-model
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

CHATML = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)
SPECIALS = ["<|im_start|>", "<|im_end|>"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "finetune" / "out" / "tiny-model"))
    p.add_argument("--vocab", type=int, default=2000)
    args = p.parse_args(argv)

    import sentencepiece as spm
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizer

    from kisisel_asistan.ft.dataset import build

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = build(scale=1.0)
    with tempfile.TemporaryDirectory() as tmp:
        corpus = Path(tmp) / "corpus.txt"
        corpus.write_text("\n".join(m["content"] for split in data.values() for r in split for m in r["messages"]),
                          encoding="utf-8")
        spm.SentencePieceTrainer.train(
            input=str(corpus), model_prefix=str(out / "tokenizer"), vocab_size=args.vocab, model_type="bpe",
            character_coverage=1.0, byte_fallback=True, user_defined_symbols=SPECIALS,
            pad_id=3, unk_id=0, bos_id=1, eos_id=2, minloglevel=2)
    tok = LlamaTokenizer.from_pretrained(out, legacy=False, add_bos_token=False, add_eos_token=False)
    tok.eos_token = "<|im_end|>"
    tok.pad_token = "<pad>" if "<pad>" in tok.get_vocab() else tok.unk_token
    tok.chat_template = CHATML
    tok.save_pretrained(out)

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                      bos_token_id=tok.bos_token_id, eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"),
                      pad_token_id=tok.pad_token_id, tie_word_embeddings=False)
    LlamaForCausalLM(cfg).save_pretrained(out)
    print(f"tiny model ({sum(p.numel() for p in LlamaForCausalLM(cfg).parameters()):,} params, "
          f"vocab {len(tok)}) saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
