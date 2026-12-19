"""Sentence-aware chunking with punctuation-driven pause lengths."""
import re

TERM = ".!؟?…"
_SENT = re.compile(r"(?<=[\.\!\?؟…؛])\s+|\n")
_SOFT = re.compile(r"(?<=[,،;؛:])\s+")


def _pause(chunk: str) -> float:
    c = chunk.rstrip()[-1:]
    if c in TERM: return 0.45
    if c in "؛:": return 0.30
    return 0.20


def _split_para(p: str, max_chars: int) -> list[str]:
    pieces: list[str] = []
    for s in (x.strip() for x in _SENT.split(p) if x and x.strip()):
        if len(s) <= max_chars:
            pieces.append(s); continue
        cur = ""
        for part in _SOFT.split(s):
            while len(part) > max_chars:                      # last resort: hard split on a space
                cut = part.rfind(" ", 0, max_chars); cut = cut if cut > 0 else max_chars
                if cur: pieces.append(cur); cur = ""
                pieces.append(part[:cut].strip() + "،"); part = part[cut:].strip()
            if len(cur) + len(part) + 1 <= max_chars: cur = f"{cur} {part}".strip()
            else:
                if cur: pieces.append(cur)
                cur = part
        if cur: pieces.append(cur)
    merged: list[str] = []                                   # avoid choppy 2-word clips
    for x in pieces:
        if merged and len(merged[-1]) < 45 and len(merged[-1]) + len(x) + 1 <= max_chars \
           and merged[-1][-1:] in TERM + "،":
            merged[-1] = f"{merged[-1]} {x}"
        else: merged.append(x)
    return [m for m in merged if re.search(r"\w", m)]


def split_text(text: str, max_chars: int = 180) -> list[tuple[str, float]]:
    """-> [(chunk, pause_seconds_after)]; paragraph ends get a longer pause."""
    out: list[tuple[str, float]] = []
    for para in re.split(r"\n\s*\n", text.strip()):
        ch = _split_para(para.strip(), max_chars)
        for i, c in enumerate(ch):
            p = _pause(c)
            out.append((c, max(p, 0.9) if i == len(ch) - 1 else p))
    return out
