"""Turn short time phrases (Turkish or English) into datetimes.

The model never does date arithmetic. It copies the user's phrase into a normal form such as
"yarın 10:00" or "in 2 hours", and this module resolves it against the clock. That keeps the
fine-tuning target simple and makes reminders deterministic and testable.

Supported:
  2027-01-15 14:30 / 15.01.2027 14:30 / 2027-01-15
  dün|yesterday, bugün|today [HH:MM], yarın|tomorrow [HH:MM], öbür gün|day after tomorrow [HH:MM]
  N dakika/saat/gün sonra, in N minutes/hours/days
  pazartesi..pazar / monday..sunday [HH:MM]  (the next such day)
  bare HH:MM (today, or tomorrow if already past)
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta

DEFAULT_HOUR = 9

_WEEKDAYS = {
    "pazartesi": 0, "salı": 1, "sali": 1, "çarşamba": 2, "carsamba": 2, "perşembe": 3, "persembe": 3,
    "cuma": 4, "cumartesi": 5, "pazar": 6,
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
}
_UNITS = {
    "dakika": "minutes", "dk": "minutes", "minute": "minutes", "minutes": "minutes", "min": "minutes", "mins": "minutes",
    "saat": "hours", "hour": "hours", "hours": "hours", "hr": "hours", "hrs": "hours",
    "gün": "days", "gun": "days", "day": "days", "days": "days",
    "hafta": "weeks", "week": "weeks", "weeks": "weeks",
}

_TIME = re.compile(r"(?:saat\s*)?\b(\d{1,2})[:.](\d{2})\b|\b(\d{1,2})\s*(am|pm)\b", re.I)
_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{1,2}):(\d{2}))?\b")
_DOTTED = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})(?:\s+(\d{1,2})[:.](\d{2}))?\b")
_RELATIVE = re.compile(
    r"\b(?:in\s+)?(\d+|bir|yarım|an|a|half an?)\s*(dakika|dk|minutes?|mins?|saat|hours?|hrs?|gün|gun|days?|hafta|weeks?)\b\s*(?:sonra|later)?",
    re.I,
)


class TimeParseError(ValueError):
    pass


def _lower(text: str) -> str:
    # Turkish-aware lowercase: "İ" -> "i", "I" -> "ı" would break English, so only fix "İ".
    return text.replace("İ", "i").lower().strip()


def _clock(text: str) -> tuple[int, int] | None:
    m = _TIME.search(text)
    if not m:
        return None
    if m.group(1) is not None:
        hour, minute = int(m.group(1)), int(m.group(2))
    else:
        hour, minute = int(m.group(3)) % 12, 0
        if m.group(4).lower() == "pm":
            hour += 12
    if hour > 23 or minute > 59:
        raise TimeParseError(f"invalid clock time in {text!r}")
    return hour, minute


def _at(day: datetime, clock: tuple[int, int] | None) -> datetime:
    hour, minute = clock if clock else (DEFAULT_HOUR, 0)
    return day.replace(hour=hour, minute=minute, second=0, microsecond=0)


def parse_when(phrase: str, now: datetime | None = None) -> datetime:
    """Resolve a time phrase. Raises TimeParseError if nothing usable is found."""
    now = (now or datetime.now()).replace(second=0, microsecond=0)
    text = _lower(phrase)
    if not text:
        raise TimeParseError("empty time phrase")

    m = _ISO.search(text)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        clock = (int(m.group(4)), int(m.group(5))) if m.group(4) else None
        return _at(datetime(y, mo, d), clock)
    m = _DOTTED.search(text)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        clock = (int(m.group(4)), int(m.group(5))) if m.group(4) else None
        return _at(datetime(y, mo, d), clock)

    m = _RELATIVE.search(text)
    if m and not _TIME.search(text[: m.start()] + text[m.end():]):
        raw = m.group(1).lower()
        amount = {"bir": 1, "an": 1, "a": 1}.get(raw)
        if raw.startswith("half") or raw == "yarım":
            amount = 0.5
        if amount is None:
            amount = int(raw)
        unit = _UNITS[m.group(2).lower()]
        return now + timedelta(**{unit: amount})

    clock = _clock(text)
    if "öbür gün" in text or "obur gun" in text or "day after tomorrow" in text:
        return _at(now + timedelta(days=2), clock)
    if re.search(r"\bdün\b|\bdun\b|yesterday", text):
        return _at(now - timedelta(days=1), clock)
    if "yarın" in text or "yarin" in text or "tomorrow" in text:
        return _at(now + timedelta(days=1), clock)
    if "bugün" in text or "bugun" in text or "today" in text or "tonight" in text or "bu akşam" in text:
        if clock is None and ("tonight" in text or "akşam" in text):
            clock = (20, 0)
        if clock is None:
            clock = (now.hour + 1, 0) if now.hour < 23 else (23, 59)
        return _at(now, clock)

    for name, weekday in _WEEKDAYS.items():
        if re.search(rf"\b{name}\b", text):
            # "pazar" is a prefix of "pazartesi"; the word-boundary regex keeps them apart.
            days = (weekday - now.weekday()) % 7 or 7
            return _at(now + timedelta(days=days), clock)

    if clock is not None:
        candidate = _at(now, clock)
        return candidate if candidate > now else candidate + timedelta(days=1)

    raise TimeParseError(f"could not understand the time {phrase!r}")
