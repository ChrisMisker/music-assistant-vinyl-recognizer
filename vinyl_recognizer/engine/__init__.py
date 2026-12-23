"""
The recognition engine: one live stream in, names, positions and plays out; no Music Assistant.

Modules (each opens with the question its part answers):
    rules     every threshold, with why it has its value (read as ``rules.NAME`` at call time)
    segment   where a piece of music starts and ends
    song      which song it is, and how sure
    timeline  where in the song, how long it is, when it ends
    record    which record, side and track; what comes next
    play      what the user sees (Now Playing, the Played page)
    evidence  facts from fingerprints, no decisions
    passage   the shared record of one piece of music
    core      the engine loop (its methods move into the parts' modules step by step)

The names below are the engine's public face, used by the provider, the scripts and the tests.
"""

from .core import Handover, RecognitionEngine
from .evidence import TimelineEvidence, coherent_votes_required, same_audio_votes
from .passage import Passage
from .segment import GapDetector, GapEvent, GapSettings
from .song import Decision, MatchConfirmer

__all__ = [
    "Decision",
    "GapDetector",
    "GapEvent",
    "GapSettings",
    "Handover",
    "MatchConfirmer",
    "Passage",
    "RecognitionEngine",
    "TimelineEvidence",
    "coherent_votes_required",
    "same_audio_votes",
]
