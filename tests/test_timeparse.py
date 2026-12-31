from datetime import datetime

import pytest

from kisisel_asistan.timeparse import TimeParseError, parse_when

NOW = datetime(2027, 1, 4, 14, 0)  # Monday


@pytest.mark.parametrize("phrase,expected", [
    ("yarın 10:00", datetime(2027, 1, 5, 10, 0)),
    ("tomorrow 09:30", datetime(2027, 1, 5, 9, 30)),
    ("tomorrow at 9pm", datetime(2027, 1, 5, 21, 0)),
    ("bugün 17:30", datetime(2027, 1, 4, 17, 30)),
    ("today", datetime(2027, 1, 4, 15, 0)),
    ("bu akşam", datetime(2027, 1, 4, 20, 0)),
    ("öbür gün 08:00", datetime(2027, 1, 6, 8, 0)),
    ("2 saat sonra", datetime(2027, 1, 4, 16, 0)),
    ("30 dakika sonra", datetime(2027, 1, 4, 14, 30)),
    ("in 45 minutes", datetime(2027, 1, 4, 14, 45)),
    ("in 1 hour", datetime(2027, 1, 4, 15, 0)),
    ("in 3 days", datetime(2027, 1, 7, 14, 0)),
    ("cuma 14:00", datetime(2027, 1, 8, 14, 0)),
    ("pazar 10:00", datetime(2027, 1, 10, 10, 0)),
    ("pazartesi 08:00", datetime(2027, 1, 11, 8, 0)),  # today is Monday -> next week
    ("friday 18:15", datetime(2027, 1, 8, 18, 15)),
    ("2027-02-15 14:30", datetime(2027, 2, 15, 14, 30)),
    ("15.02.2027 09:00", datetime(2027, 2, 15, 9, 0)),
    ("2027-02-15", datetime(2027, 2, 15, 9, 0)),
    ("10:00", datetime(2027, 1, 5, 10, 0)),  # already past today -> tomorrow
    ("16:00", datetime(2027, 1, 4, 16, 0)),
    ("YARIN 10:00", datetime(2027, 1, 5, 10, 0)),
    ("dün 09:00", datetime(2027, 1, 3, 9, 0)),
])
def test_phrases(phrase, expected):
    assert parse_when(phrase, NOW) == expected


@pytest.mark.parametrize("phrase", ["", "sometime", "yarın 25:00", "asap"])
def test_bad_phrases(phrase):
    with pytest.raises(TimeParseError):
        parse_when(phrase, NOW)
