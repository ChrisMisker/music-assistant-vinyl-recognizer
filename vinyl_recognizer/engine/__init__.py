"""
The recognition engine: one live stream in, names, positions and plays out; no Music Assistant.

Modules:
    rules   every threshold, with why it has its value (read as ``rules.NAME`` at call time)
    core    the engine itself (being split into one module per part, see each module's docstring)

The names below are the engine's public face, used by the provider, the scripts and the tests.
"""

from .core import (
    Decision,
    GapDetector,
    GapEvent,
    GapSettings,
    MatchConfirmer,
    Passage,
    RecognitionEngine,
    TimelineEvidence,
    coherent_votes_required,
    same_audio_votes,
)

__all__ = [
    "Decision",
    "GapDetector",
    "GapEvent",
    "GapSettings",
    "MatchConfirmer",
    "Passage",
    "RecognitionEngine",
    "TimelineEvidence",
    "coherent_votes_required",
    "same_audio_votes",
]
