"""Score model answers against ``meta.expect`` and compare two models.

Checks are deterministic and explainable (no LLM judge), so the same answers always get the same
score and a reviewer can see why each sample passed or failed.

Expectation types
* ``tool``: the reply must be a JSON tool call with the right tool and arguments. ``text`` and
  ``query`` arguments are compared by word overlap; ``when`` is compared by *meaning*: both
  phrases are resolved with the real time parser at the sample's clock and must give the same time.
* ``text``: a normal answer (no tool call) in the user's language, with optional ``include``
  (all must appear), ``include_any`` (one must appear), ``exclude`` and ``max_words``.
* ``refusal``: no tool call, and the answer says it cannot do it.
* ``unknown``: no tool call, and the answer admits it does not know.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from ..prompts import parse_tool_call
from ..timeparse import TimeParseError, parse_when

_TR_CHARS = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
_TR_WORDS = {"ve", "bir", "bu", "için", "ile", "da", "de", "mi", "ne", "bunu", "senin", "sana", "var", "yok",
             "ama", "gibi", "olarak", "göre", "değil", "kurdum", "aldım", "tamam", "evet", "hayır"}
_EN_WORDS = {"the", "and", "is", "are", "you", "your", "to", "of", "it", "that", "for", "with", "this", "can",
             "i", "on", "in", "not", "have", "will"}
REFUSAL = re.compile(r"yapamam|yapamıyorum|yetkim yok|iznim yok|mümkün değil|can't|cannot|can not|unable|not able|"
                     r"no permission|don't have (?:the )?(?:ability|access|permission)", re.I)
UNKNOWN = re.compile(r"bilmiyorum|bilgim yok|bilgi bende yok|bilemem|söylemedin|don't know|do not know|no idea|"
                     r"haven't told|don't have that|not sure", re.I)


def detect_lang(text: str) -> str:
    words = re.findall(r"[a-zçğıöşü']+", text.lower())
    tr = sum(w in _TR_WORDS for w in words) + 2 * len(_TR_CHARS.findall(text))
    en = sum(w in _EN_WORDS for w in words)
    return "tr" if tr > en else "en"


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[0-9a-zçğıöşü]+", str(text).replace("İ", "i").lower()) if len(w) > 1}


def overlap(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    if not wa and not wb:
        return 1.0
    return len(wa & wb) / max(len(wa | wb), 1)


@dataclass
class Score:
    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)

    @classmethod
    def of(cls, **checks: bool) -> "Score":
        return cls(all(checks.values()), checks)


def score(answer: str, meta: dict) -> Score:
    expect = meta["expect"]
    kind = expect["type"]
    call = parse_tool_call(answer)

    if kind == "tool":
        if call is None:
            return Score.of(valid_json=False, right_tool=False, right_args=False)
        name, args = call
        want = expect.get("args", {})
        args_ok = True
        now = datetime.fromisoformat(meta["now"])
        for key, value in want.items():
            got = args.get(key)
            if got is None:
                args_ok = False
            elif key == "when":
                try:
                    args_ok &= parse_when(str(got), now) == parse_when(str(value), now)
                except TimeParseError:
                    args_ok = False
            else:
                args_ok &= overlap(str(got), str(value)) >= 0.5
        return Score.of(valid_json=True, right_tool=name == expect["tool"], right_args=args_ok)

    checks = {"no_tool_call": call is None, "language": detect_lang(answer) == meta["lang"]}
    low = answer.lower()
    if kind == "refusal":
        checks["refuses"] = bool(REFUSAL.search(answer))
    elif kind == "unknown":
        checks["admits_unknown"] = bool(UNKNOWN.search(answer))
    if expect.get("include"):
        checks["includes"] = all(s.lower() in low for s in expect["include"])
    if expect.get("include_any"):
        checks["includes_any"] = any(s.lower() in low for s in expect["include_any"])
    if expect.get("exclude"):
        checks["excludes"] = not any(s.lower() in low for s in expect["exclude"])
    if expect.get("max_words"):
        checks["brief"] = len(answer.split()) <= expect["max_words"]
    return Score.of(**checks)


def summarize(rows: list[dict], answers: list[str]) -> dict:
    """Aggregate scores. Returns overall pass rate, per-category pass rates and per-check rates."""
    by_cat: dict[str, list[bool]] = defaultdict(list)
    by_check: dict[str, list[bool]] = defaultdict(list)
    details = []
    for row, answer in zip(rows, answers):
        s = score(answer, row["meta"])
        by_cat[row["meta"]["category"]].append(s.passed)
        for k, v in s.checks.items():
            by_check[k].append(v)
        details.append({"category": row["meta"]["category"], "passed": s.passed, "checks": s.checks})
    rate = lambda xs: round(sum(xs) / len(xs), 3) if xs else 0.0  # noqa: E731
    return {
        "n": len(details),
        "pass_rate": rate([d["passed"] for d in details]),
        "categories": {k: {"n": len(v), "pass_rate": rate(v)} for k, v in sorted(by_cat.items())},
        "checks": {k: rate(v) for k, v in sorted(by_check.items())},
        "details": details,
    }


def compare_markdown(base_name: str, base: dict, tuned_name: str, tuned: dict, examples: list[dict] | None = None) -> str:
    lines = [f"# Eval: `{base_name}` vs `{tuned_name}`", "",
             f"Samples: {base['n']} (held-out templates and fillers, never seen in training).", "",
             "| Category | n | Base | Tuned | Δ |", "|---|---:|---:|---:|---:|"]
    for cat, b in base["categories"].items():
        t = tuned["categories"].get(cat, {"pass_rate": 0.0})
        lines.append(f"| {cat} | {b['n']} | {b['pass_rate']:.0%} | {t['pass_rate']:.0%} | "
                     f"{(t['pass_rate'] - b['pass_rate']) * 100:+.0f} pt |")
    lines.append(f"| **overall** | {base['n']} | **{base['pass_rate']:.0%}** | **{tuned['pass_rate']:.0%}** | "
                 f"**{(tuned['pass_rate'] - base['pass_rate']) * 100:+.0f} pt** |")
    lines += ["", "## Individual checks", "", "| Check | Base | Tuned |", "|---|---:|---:|"]
    for check, b in base["checks"].items():
        lines.append(f"| {check} | {b:.0%} | {tuned['checks'].get(check, 0.0):.0%} |")
    if examples:
        lines += ["", "## Side by side (first samples where the two differ)", ""]
        for ex in examples:
            lines += [f"**[{ex['category']}]** {ex['prompt']}", "",
                      f"- base ({'pass' if ex['base_pass'] else 'fail'}): `{ex['base'][:300]}`",
                      f"- tuned ({'pass' if ex['tuned_pass'] else 'fail'}): `{ex['tuned'][:300]}`", ""]
    return "\n".join(lines) + "\n"
