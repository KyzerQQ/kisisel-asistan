"""Keyword search (BM25) over your own text files, with no external services.

Only files inside the configured folder are read: paths are resolved (symlinks too) and must stay
under that folder. Hidden files, files over ``MAX_FILE_BYTES`` and other extensions are skipped.
The index is rebuilt when a file's size or modification time changes.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

EXTENSIONS = {".md", ".txt", ".markdown", ".rst"}
MAX_FILE_BYTES = 2_000_000
CHUNK_CHARS = 900
CHUNK_OVERLAP = 150

_WORD = re.compile(r"[0-9a-zçğıöşü]+", re.I)
_STOP = {
    # English
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "be", "it", "this", "that",
    "with", "as", "at", "by", "what", "my", "me", "i", "do", "does", "about",
    # Turkish
    "ve", "veya", "ile", "bir", "bu", "şu", "o", "da", "de", "mi", "mı", "mu", "mü", "ne", "için", "gibi", "çok",
    "daha", "en", "ki", "ama", "nedir", "nasıl", "hakkında", "benim",
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("İ", "i").replace("I", "ı")
    return text.lower()


def tokenize(text: str) -> list[str]:
    tokens = []
    for word in _WORD.findall(normalize(text)):
        if word in _STOP or len(word) < 2:
            continue
        # Crude stemming for an agglutinative language: keep the first 6 letters of long words so
        # "toplantı", "toplantıda" and "toplantının" meet. Good enough for keyword recall.
        tokens.append(word[:6] if len(word) > 6 else word)
    return tokens


def chunk(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        # prefer to cut at a paragraph or sentence boundary
        if end < len(text):
            cut = max(text.rfind("\n\n", start, end), text.rfind(". ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


@dataclass
class Chunk:
    path: str  # relative to the docs folder
    index: int
    text: str
    tf: Counter = field(repr=False)
    length: int = 0


@dataclass
class Hit:
    path: str
    score: float
    text: str


def safe_files(root: Path) -> list[Path]:
    root = root.resolve()
    out = []
    if not root.is_dir():
        return out
    for path in sorted(root.rglob("*")):
        rel_parts = path.relative_to(root).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if path.suffix.lower() not in EXTENSIONS or not path.is_file():
            continue
        real = path.resolve()
        if real != root and root not in real.parents:  # symlink pointing outside the folder
            continue
        if real.stat().st_size > MAX_FILE_BYTES:
            continue
        out.append(path)
    return out


class DocIndex:
    def __init__(self, root: Path, k1: float = 1.5, b: float = 0.75):
        self.root = Path(root).expanduser().resolve()
        self.k1, self.b = k1, b
        self.chunks: list[Chunk] = []
        self.df: Counter = Counter()
        self.avg_len = 0.0
        self._signature: tuple = ()

    def _current_signature(self) -> tuple:
        return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in safe_files(self.root))

    def refresh(self, force: bool = False) -> int:
        """(Re)build the index if files changed. Returns the number of chunks."""
        sig = self._current_signature()
        if sig == self._signature and not force:
            return len(self.chunks)
        chunks: list[Chunk] = []
        for path, _, _ in sig:
            p = Path(path)
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            rel = p.relative_to(self.root).as_posix()
            for i, piece in enumerate(chunk(text)):
                tokens = tokenize(f"{rel} {piece}")
                chunks.append(Chunk(rel, i, piece, Counter(tokens), len(tokens)))
        self.chunks = chunks
        self.df = Counter(t for c in chunks for t in c.tf)
        self.avg_len = sum(c.length for c in chunks) / len(chunks) if chunks else 0.0
        self._signature = sig
        return len(chunks)

    def search(self, query: str, k: int = 3) -> list[Hit]:
        self.refresh()
        terms = tokenize(query)
        if not terms or not self.chunks:
            return []
        n = len(self.chunks)
        scored = []
        for c in self.chunks:
            score = 0.0
            for t in set(terms):
                tf = c.tf.get(t, 0)
                if not tf:
                    continue
                idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                denom = tf + self.k1 * (1 - self.b + self.b * c.length / (self.avg_len or 1))
                score += idf * tf * (self.k1 + 1) / denom
            if score > 0:
                scored.append((score, c))
        scored.sort(key=lambda x: -x[0])
        return [Hit(c.path, round(s, 3), c.text) for s, c in scored[:k]]
