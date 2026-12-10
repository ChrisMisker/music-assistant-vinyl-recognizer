"""Shazam first, AudD as a sparing backup."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest

from vinyl_recognizer.recognition import NoMatch, RecognitionError
from vinyl_recognizer.services import FALLBACK_INTERVAL_SECONDS, FallbackRecognizer


class _Service:
    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.calls = 0

    async def __call__(self, _wav: bytes) -> Any:
        self.calls += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def _recognizer(primary: _Service, fallback: _Service) -> tuple[FallbackRecognizer, list[float]]:
    now = [0.0]
    return FallbackRecognizer(
        primary, fallback, logging.getLogger("test"), clock=lambda: now[0]
    ), now


def test_a_shazam_hit_never_asks_audd() -> None:
    shazam, audd = _Service({"artist": "A", "title": "T"}), _Service()
    recognize, _ = _recognizer(shazam, audd)
    assert asyncio.run(recognize(b"wav")) == {"artist": "A", "title": "T"}
    assert audd.calls == 0


def test_audd_backs_up_a_miss_or_a_refusal_at_most_once_per_interval() -> None:
    refused = RecognitionError("Shazam refused the request (6 tries, HTTP 429)")
    shazam = _Service(NoMatch("no match"), refused, NoMatch("no match"))
    audd = _Service({"artist": "B", "title": "U"}, {"artist": "C", "title": "V"})
    recognize, now = _recognizer(shazam, audd)
    assert asyncio.run(recognize(b"wav")) == {"artist": "B", "title": "U"}
    now[0] = 30.0
    with pytest.raises(RecognitionError, match="refused"):  # AudD not due yet
        asyncio.run(recognize(b"wav"))
    now[0] = FALLBACK_INTERVAL_SECONDS
    assert asyncio.run(recognize(b"wav")) == {"artist": "C", "title": "V"}
    assert audd.calls == 2
