"""Write the synthetic dataset to finetune/data/{train,val,eval}.jsonl.

    python finetune/build_data.py            # full size
    python finetune/build_data.py --stats    # also print counts per category
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kisisel_asistan.ft.dataset import read_jsonl, write  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "finetune" / "data"))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--stats", action="store_true")
    args = p.parse_args(argv)
    counts = write(Path(args.out), seed=args.seed)
    print(json.dumps(counts))
    if args.stats:
        for split in counts:
            rows = read_jsonl(Path(args.out) / f"{split}.jsonl")
            print(split, dict(Counter(r["meta"]["category"] for r in rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
