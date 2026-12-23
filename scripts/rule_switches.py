"""
Switch single engine rules off in a replay, without changing engine.py (ablation per rule).

    uv run python scripts/replay_recording.py <folder> --off local-end-check [--off ...]
    uv run python scripts/replay_recording.py <folder> --off list

A measurement tool for the 0.3 engine work (docs/measurements/2026-12-21-rule-inventory), not part
of the provider. Each switch replaces one RecognitionEngine method in the replay process with the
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

from vinyl_recognizer.engine import RecognitionEngine

# switch name -> (method, neutral answer, what switching it off means)
SWITCHES: dict[str, tuple[str, Any, str]] = {
    # segment
    "needle-drop-gap": ("_confirm_needle_drop", None, "a gap never confirms a needle drop"),
    "local-start-by-gap": (
        "_confirm_local_start",
        False,
        "a gap where a distrusted local start said never trusts it after all",
    ),
    "end-needle-drop": ("_end_needle_drop", None, "no retried end check after a needle drop"),
    "soft-boundary": ("_end_at_track_end", None, "no track boundary at the expected end (no gap)"),
    "length-check": (
        "_check_past_length",
        False,
        "a song identified past its known length is not asked about (no end guard, as in 0.2)",
    ),
    # song
    "postpone-service": ("_postpone_audd", False, "never wait one lookup for a local candidate"),
    "clean-sample-wait": ("_wait_for_clean_sample", False, "send a sample with stream holes"),
    "title-check": ("_title_check_due", False, "no title check by the service after learning"),
    "title-unanswered": ("_title_check_unanswered", None, "nothing done when it stays unanswered"),
    "neighbour-confirm": ("_confirm_by_neighbour", None, "no confirmation by the next track"),
    "compare-last-play": ("_compare_with_last_play", None, "no comparison with the last play"),
    "misnamed-before": ("_misnamed_before", False, "no renaming of a doubted passage"),
    # timeline
    "agreeing-start": (
        "_agreeing_start",
        False,
        "two agreeing service timecodes do not place a needle drop",
    ),
    "duration-check": ("_duration_check_due", False, "no service request for a missing length"),
    "speed-check": ("_speed_check_due", False, "no speed check by the service (AudD)"),
    "end-check": ("_end_check_due", False, "no service end check"),
    "local-end-check": ("_local_end_check_due", False, "no local end check"),
    "decide-position": ("_decide_position", None, "no position decided later from lookups"),
    "observe-length": ("_observe_length", None, "no length observed at a gap"),
    "catalogue-length": ("_learn_catalogue_length", None, "no length from Apple's catalogue"),
    "learn-speed-on-known": ("_learn_speed_on_known", None, "no speed learning on known tracks"),
    # record
    "check-prediction": ("_check_prediction", None, "a predicted track is never checked"),
    "side-end-confirm": ("_confirm_at_side_end", None, "no confirmation when the side ends"),
    "side-end-drop": ("_drop_prediction_at_side_end", None, "no dropping at the side end"),
    "record-context-at-gap": ("_record_context_at_gap", None, "no length check of a prediction"),
    "past-record-length": ("_at_track_end", None, "a prediction may run past its record length"),
    # play
    "join-soft-boundary": ("_join_after_soft_boundary", None, "no join after a soft boundary"),
    "join-last-entry": ("_join_last_entry", None, "no join into the last Played entry"),
    "continues-play": ("_continues_play", None, "a passage never continues the play before a gap"),
    # memory
    "early-windows": ("_store_early_windows", None, "the start of the track is not learned"),
}


def switch_off(names: list[str]) -> list[str]:
    """Replace the named rules' methods with their neutral answer; return a line per switch."""
    lines = []
    for name in names:
        if name not in SWITCHES:
            sys.exit(f"--off {name}: unknown rule; --off list shows them")
        method, neutral, meaning = SWITCHES[name]
        original = getattr(RecognitionEngine, method)
        if inspect.iscoroutinefunction(original):

            async def off(*_args: Any, _value: Any = neutral, **_kwargs: Any) -> Any:
                return _value

        else:

            def off(*_args: Any, _value: Any = neutral, **_kwargs: Any) -> Any:  # type: ignore[misc]
                return _value

        setattr(RecognitionEngine, method, off)
        lines.append(f"rule switched off: {name} ({method} -> {neutral!r}): {meaning}")
    return lines


def listing() -> str:
    """Return the switches, one per line."""
    return "\n".join(
        f"{name:22} {method:28} {meaning}" for name, (method, _n, meaning) in SWITCHES.items()
    )


def check() -> list[str]:
    """Return a line per switch whose method no longer exists (the engine changed)."""
    return [
        f"{name}: RecognitionEngine.{method} is gone"
        for name, (method, _n, _m) in SWITCHES.items()
        if not hasattr(RecognitionEngine, method)
    ]
