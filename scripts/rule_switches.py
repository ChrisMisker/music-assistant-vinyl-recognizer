"""
Switch single engine rules off in a replay, without changing the engine (ablation per rule).

    uv run python scripts/replay_recording.py <folder> --off local-end-check [--off ...]
    uv run python scripts/replay_recording.py <folder> --off list

A measurement tool for the 0.3 engine work (docs/measurements/2026-12-21-rule-inventory), not part
of the provider. Each switch replaces one method of an engine part in the replay process with the
answer that means "this rule does nothing": False for a "due"/"done" question, None for an action
or an optional result. Only rules whose neutral answer is that plain are listed; a rule that
chooses between two values (e.g. which song start to trust) needs its own switch, written after
its rule card.

Origins (commit, date, the incident) are in docs/measurements/2026-12-21-rule-inventory/origins.txt.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vinyl_recognizer.engine import core

# switch name -> ("Class.method" of the engine part, neutral answer, what switching it off means)
SWITCHES: dict[str, tuple[str, Any, str]] = {
    # segment
    "start-by-gap": (
        "TimelinePart.confirm_start_by_gap",
        False,
        "a gap never confirms a distrusted song start (service timecode or local position)",
    ),
    "soft-boundary": (
        "SegmentPart._end_at_track_end",
        None,
        "no track boundary at the expected end (no gap)",
    ),
    "length-check": (
        "TimelinePart._check_past_length",
        False,
        "a song identified past its known length is not asked about (no end guard, as in 0.2)",
    ),
    # song
    "postpone-service": (
        "SongPart.postpones_service",
        False,
        "never wait one lookup for a local candidate",
    ),
    "clean-sample-wait": (
        "ServicePart.wait_for_clean_sample",
        False,
        "send a sample with stream holes",
    ),
    "title-check": (
        "SongPart.title_check_due",
        False,
        "no title check by the service after learning",
    ),
    "title-unanswered": (
        "SongPart._title_check_unanswered",
        None,
        "nothing done when it stays unanswered",
    ),
    "expected-needs-two": (
        "SongPart.contradicts_expected",
        False,
        "one service answer replaces the song expected to go on after a quiet moment",
    ),
    "expected-stays-shown": (
        "SongPart.keeps_expected_shown",
        False,
        "the placeholder after a quiet moment's first unanswered lookup, as before",
    ),
    "neighbour-confirm": (
        "RecordPart._confirm_by_neighbour",
        None,
        "no confirmation by the next track",
    ),
    "compare-last-play": (
        "RecordPart._compare_with_last_play",
        None,
        "no comparison with the last play",
    ),
    "misnamed-before": ("RecordPart._misnamed_before", False, "no renaming of a doubted passage"),
    # timeline
    "agreeing-start": (
        "TimelinePart.agreeing_start",
        False,
        "two agreeing service timecodes do not place a needle drop",
    ),
    "duration-check": (
        "TimelinePart.duration_check_due",
        False,
        "no service request for a missing length",
    ),
    "speed-check": ("SpeedPart.speed_check_due", False, "no speed check by the service (AudD)"),
    "end-check": ("SegmentPart.end_check_due", False, "no service end check of a needle drop"),
    "local-end-check": ("SegmentPart.local_end_check_due", False, "no local end check"),
    "decide-position": (
        "TimelinePart.decide_position",
        None,
        "no position decided later from lookups",
    ),
    "observe-length": ("TimelinePart.observe_length", None, "no length observed at a gap"),
    "catalogue-length": (
        "TimelinePart._learn_catalogue_length",
        None,
        "no length from Apple's catalogue",
    ),
    "learn-speed-on-known": (
        "SpeedPart._learn_speed_on_known",
        None,
        "no speed learning on known tracks",
    ),
    # record
    "check-prediction": ("RecordPart.check_prediction", None, "a predicted track is never checked"),
    "side-end": (
        "RecordPart.at_side_end",
        None,
        "a long silence never ends the side (no drop, no last-track confirmation)",
    ),
    "record-context-at-gap": (
        "RecordPart.record_context_at_gap",
        None,
        "no length check of a prediction",
    ),
    "contradiction-needs-two": (
        "RecordPart.contradicts",
        False,
        "one service answer replaces the record's prediction",
    ),
    "side-start-needs-two": (
        "RecordPart.contradicts_side_start",
        False,
        "one service answer at a side start may name any track of the record in context",
    ),
    "past-record-length": (
        "RecordPart.past_record_length",
        None,
        "a prediction may run past its record length",
    ),
    # play
    "join-soft-boundary": (
        "PlayPart.join_after_soft_boundary",
        None,
        "no join after a soft boundary",
    ),
    "continues-play": (
        "PlayPart.continues_play",
        None,
        "a passage never continues the play before a gap (nor joins its entry)",
    ),
    # memory
    "early-windows": (
        "MemoryPart.store_early_windows",
        None,
        "the start of the track is not learned",
    ),
}


def switch_off(names: list[str]) -> list[str]:
    """Replace the named rules' methods with their neutral answer; return a line per switch."""
    lines = []
    for name in names:
        if name not in SWITCHES:
            sys.exit(f"--off {name}: unknown rule; --off list shows them")
        method, neutral, meaning = SWITCHES[name]
        owner, attribute = _resolve(method)
        original = getattr(owner, attribute)
        if inspect.iscoroutinefunction(original):

            async def off(*_args: Any, _value: Any = neutral, **_kwargs: Any) -> Any:
                return _value

        else:

            def off(*_args: Any, _value: Any = neutral, **_kwargs: Any) -> Any:  # type: ignore[misc]
                return _value

        setattr(owner, attribute, off)
        lines.append(f"rule switched off: {name} ({method} -> {neutral!r}): {meaning}")
    return lines


def listing() -> str:
    """Return the switches, one per line."""
    return "\n".join(
        f"{name:22} {method:40} {meaning}" for name, (method, _n, meaning) in SWITCHES.items()
    )


def _resolve(method: str) -> tuple[type, str]:
    """Return (the part's class, the method's name) for "Class.method"."""
    class_name, _, attribute = method.partition(".")
    return getattr(core, class_name), attribute


def check() -> list[str]:
    """Return a line per switch whose method no longer exists (the engine changed)."""
    lines = []
    for name, (method, _n, _m) in SWITCHES.items():
        class_name, _, attribute = method.partition(".")
        owner = getattr(core, class_name, None)
        if owner is None or not hasattr(owner, attribute):
            lines.append(f"{name}: {method} is gone")
    return lines
