"""Shazam client: answer parsing, the same-request retry on 429, Apple lengths. No network."""

from __future__ import annotations

import asyncio
import io
import logging
import wave
from typing import Any, Self

import numpy as np
import pytest

from vinyl_recognizer.recognition import NoMatch, RecognitionError, hit_timecode
from vinyl_recognizer.shazam_client import (
    RETRY_DELAYS_SECONDS,
    ShazamClient,
    apple_music_id,
    parse_apple_length,
    parse_response,
)

# the shape of a real answer (2026-12-10), trimmed
ANSWER: dict[str, Any] = {
    "matches": [{"id": "1", "offset": 12.642789062, "timeskew": 0.0149, "frequencyskew": 0.0139}],
    "track": {
        "key": "40333609",
        "title": "I Could Have Been a Sailor",
        "subtitle": "Peter Allen",
        "url": "https://www.shazam.com/track/40333609/i-could-have-been-a-sailor",
        "isrc": "USAM17900123",
        "images": {
            "coverart": "https://is1-ssl.mzstatic.com/image/thumb/Music/v4/aa/400x400cc.jpg",
            "coverarthq": "https://is1-ssl.mzstatic.com/image/thumb/Music/v4/aa/400x400cc.jpg",
        },
        "hub": {"actions": [{"name": "apple", "type": "applemusicplay", "id": "1440818890"}]},
        "sections": [
            {
                "type": "SONG",
                "metadata": [
                    {"title": "Album", "text": "I Could Have Been a Sailor"},
                    {"title": "Released", "text": "1979"},
                ],
            }
        ],
    },
}


def test_an_answer_becomes_metadata_with_the_position_at_the_sample_end() -> None:
    hit = parse_response(ANSWER, 12.0)
    assert isinstance(hit, dict)
    assert (hit["artist"], hit["title"]) == ("Peter Allen", "I Could Have Been a Sailor")
    assert hit["album"] == "I Could Have Been a Sailor"
    assert hit["artwork"].endswith("/600x600cc.jpg")
    assert hit["apple_music_id"] == "1440818890"
    assert hit["service"] == "Shazam"
    assert hit_timecode(hit) == pytest.approx(24.642789062)  # offset is the sample's start


def test_no_track_is_a_normal_miss() -> None:
    assert isinstance(parse_response({"matches": [], "tagid": "x"}, 12.0), NoMatch)
    assert isinstance(parse_response({"matches": [{"offset": 1}], "track": {}}, 12.0), NoMatch)
    with pytest.raises(RecognitionError):
        parse_response(["not", "an", "object"], 12.0)


def test_apple_ids_and_lengths() -> None:
    assert apple_music_id({"hub": {"actions": [{"type": "uri", "uri": "x"}]}}) is None
    assert parse_apple_length({"results": [{"trackTimeMillis": 225000}]}) == 225.0
    assert parse_apple_length({"results": []}) is None
    assert parse_apple_length("nonsense") is None


class _Response:
    def __init__(self, status: int, payload: Any) -> None:
        self.status = status
        self._payload = payload

    async def json(self, content_type: Any = None) -> Any:
        return self._payload

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


class _Session:
    """Answers POSTs from a script of (status, payload) and GETs (Apple) from apple."""

    def __init__(self, posts: list[tuple[int, Any]], apple: Any = None) -> None:
        self.posts = posts
        self.apple = apple
        self.sent: list[tuple[str, Any]] = []
        self.gets: list[Any] = []

    def post(self, url: str, *, json: Any, **_: Any) -> _Response:
        self.sent.append((url, json))
        return _Response(*self.posts.pop(0))

    def get(self, url: str, *, params: Any, **_: Any) -> _Response:
        self.gets.append(params)
        return _Response(200, self.apple)


def _wav(seconds: float = 12.0, rate: int = 16000) -> bytes:
    t = np.arange(int(seconds * rate)) / rate
    tone = (8000 * np.sin(2 * np.pi * 440 * t) * np.sin(2 * np.pi * 3 * t)).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(tone.tobytes())
    return out.getvalue()


def _client(session: _Session, *, apple_lengths: bool = True) -> tuple[ShazamClient, list[float]]:
    pauses: list[float] = []

    async def sleep(seconds: float) -> None:
        pauses.append(seconds)

    return ShazamClient(session, apple_lengths=apple_lengths, sleep=sleep), pauses  # type: ignore[arg-type]


def test_a_429_repeats_the_same_request_then_answers(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    session = _Session([(429, None), (429, None), (200, ANSWER)], apple={"results": []})
    client, pauses = _client(session)
    hit = asyncio.run(client.recognize(_wav()))
    messages = [r.getMessage() for r in caplog.records]
    assert sum("Shazam asked us to wait (HTTP 429" in m for m in messages) == 2
    assert "Shazam answered after 3 tries" in messages
    assert isinstance(hit, dict)
    assert pauses == list(RETRY_DELAYS_SECONDS[:2])
    assert len({url for url, _ in session.sent}) == 1  # the same URL ...
    assert all(body == session.sent[0][1] for _, body in session.sent)  # ... and body
    assert "uri" in session.sent[0][1]["signature"]  # a signature, never audio


def test_refused_every_time_is_a_failure() -> None:
    session = _Session([(429, None)] * (len(RETRY_DELAYS_SECONDS) + 1))
    client, pauses = _client(session)
    with pytest.raises(RecognitionError, match="refused"):
        asyncio.run(client.recognize(_wav()))
    assert pauses == list(RETRY_DELAYS_SECONDS)


def test_another_http_error_is_a_failure_at_once() -> None:
    client, pauses = _client(_Session([(500, None)]))
    with pytest.raises(RecognitionError, match="HTTP 500"):
        asyncio.run(client.recognize(_wav()))
    assert pauses == []


def test_the_length_comes_from_apple_once_per_recording() -> None:
    session = _Session(
        [(200, ANSWER), (200, ANSWER)], apple={"results": [{"trackTimeMillis": 225000}]}
    )
    client, _ = _client(session)
    first = asyncio.run(client.recognize(_wav()))
    second = asyncio.run(client.recognize(_wav()))
    assert isinstance(first, dict)
    assert isinstance(second, dict)
    assert first["duration_seconds"] == second["duration_seconds"] == 225.0
    assert session.gets == [{"id": "1440818890", "country": "GB"}]  # Shazam's storefront


def test_no_apple_request_when_the_option_is_off() -> None:
    session = _Session([(200, ANSWER)])
    client, _ = _client(session, apple_lengths=False)
    hit = asyncio.run(client.recognize(_wav()))
    assert isinstance(hit, dict)
    assert hit["duration_seconds"] is None
    assert session.gets == []
