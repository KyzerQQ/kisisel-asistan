"""Merge the LoRA adapter into the base model and export a GGUF file Ollama can load.

    python finetune/export.py --base Qwen/Qwen2.5-1.5B-Instruct \
        --adapter finetune/out/asistan-qlora/adapter --out finetune/out/export \
        --llama-cpp C:/tools/llama.cpp --quant Q4_K_M
    ollama create asistan-tuned -f finetune/out/export/Modelfile

Steps:
1. Load the base in 16-bit on the CPU (merging into 4-bit weights would lose precision), apply the
   adapter, ``merge_and_unload()``, save a normal Hugging Face folder (``merged/``).
2. ``convert_hf_to_gguf.py`` from llama.cpp turns that folder into ``model-f16.gguf``.
3. ``llama-quantize`` makes ``model-<quant>.gguf``. Without that binary we fall back to the
   converter's own ``q8_0`` output, which needs no extra tools.
4. Write a ``Modelfile`` with the ChatML template the model was trained on.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

MODELFILE = '''FROM ./{gguf}

# ChatML, the same template used in training (Qwen2.5 family).
TEMPLATE """{{{{- range .Messages }}}}<|im_start|>{{{{ .Role }}}}
{{{{ .Content }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
"""
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER temperature 0.2
PARAMETER num_ctx 4096
'''


def find_quantize(llama_cpp: Path) -> Path | None:
    names = ["llama-quantize", "llama-quantize.exe"]
    for sub in ["", "build/bin", "build/bin/Release", "bin"]:
        for name in names:
            cand = llama_cpp / sub / name
            if cand.is_file():
                return cand
    found = shutil.which("llama-quantize")
    return Path(found) if found else None


def merge(base: str, adapter: str, out: Path) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    merged_dir = out / "merged"
    print(f"loading {base} in float16 on CPU and applying {adapter} ...")
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(merged_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(adapter).save_pretrained(merged_dir)
    print(f"merged model saved to {merged_dir}")
    return merged_dir


def to_gguf(merged_dir: Path, out: Path, llama_cpp: Path, quant: str) -> Path:
    convert = llama_cpp / "convert_hf_to_gguf.py"
    if not convert.is_file():
        raise SystemExit(f"{convert} not found. Clone https://github.com/ggml-org/llama.cpp (see EVDE-DENE.md).")
    quantize = find_quantize(llama_cpp)
    if quantize is None and quant.upper() != "Q8_0":
        print(f"llama-quantize not found under {llama_cpp}; exporting q8_0 instead of {quant}.")
        quant = "Q8_0"
    if quant.upper() == "Q8_0":
        target = out / "model-q8_0.gguf"
        subprocess.run([sys.executable, str(convert), str(merged_dir), "--outfile", str(target), "--outtype", "q8_0"],
                       check=True)
        return target
    f16 = out / "model-f16.gguf"
    subprocess.run([sys.executable, str(convert), str(merged_dir), "--outfile", str(f16), "--outtype", "f16"],
                   check=True)
    target = out / f"model-{quant.lower()}.gguf"
    subprocess.run([str(quantize), str(f16), str(target), quant.upper()], check=True)
    return target


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", default="finetune/out/export")
    p.add_argument("--llama-cpp", help="path to a llama.cpp checkout (with convert_hf_to_gguf.py)")
    p.add_argument("--quant", default="Q4_K_M", help="Q4_K_M (default), Q5_K_M, Q8_0 ...")
    p.add_argument("--keep-f16", action="store_true")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    merged_dir = merge(args.base, args.adapter, out)
    if not args.llama_cpp:
        print("No --llama-cpp given: stopping after the merge. Re-run with --llama-cpp to make a GGUF.")
        return 0
    gguf = to_gguf(merged_dir, out, Path(args.llama_cpp), args.quant)
    if not args.keep_f16 and (out / "model-f16.gguf").exists() and gguf.name != "model-f16.gguf":
        (out / "model-f16.gguf").unlink()
    (out / "Modelfile").write_text(MODELFILE.format(gguf=gguf.name), encoding="utf-8")
    size = gguf.stat().st_size / 2**20
    print(f"\n{gguf} ({size:.0f} MiB)\nModelfile written. Next:\n"
          f"  cd {out}\n  ollama create asistan-tuned -f Modelfile\n  ollama run asistan-tuned")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
