"""
Recognition state machine for one live stream, independent of Music Assistant.

Model
-----
A *stream* (one MA analysis session) is a sequence of *passages*: continuous pieces of
music between confirmed silence gaps. An MA session is NOT a track; a whole record side
(or several) can play in one session.

    GAP  --audio resumes-->  PASSAGE(unidentified) --local hit / AudD hit--> PASSAGE(identified)
     ^                                  |                                          |
     +---------- confirmed gap ---------+------------------------------------------+

Invariants
----------
* A confirmed gap is a hard PCM boundary: no window ever mixes audio from two passages.
* A passage never matches references it learned itself (exclude_passage_id), but references
  from every earlier passage, including earlier in the same session, are eligible.
* An identified passage only learns; it does not keep matching. The lookup windows it
  computed while still unknown are stored too, so a track's start is learned as well.
* Every async task captures its Passage object and re-checks `self.passage is passage`
  before any state change, metadata report or DB write, so a late result from passage N
  can never touch passage N+1.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import uuid
from collections import Counter, deque
from contextlib import nullcontext
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from typing import TYPE_CHECKING, Any, TypeGuard, cast

from . import speed_calibration as calibration_rules
from .collection import UnconfirmedPlay, same_artist, similar_title
from .database import (
    ALIASES,
    DISCOGS_POSITION,
    DISCOGS_RELEASE_ID,
    DURATION_SOURCE,
    LENGTH_CHECKED,
    POSITION_CHECKED,
    SONG_STARTS,
    artist_key,
    title_key,
    track_key,
)
from .fingerprints import (
    DENSITY_DIVISOR,
    PANAKO_FRAME_SECONDS,
    SILENCE_FLOOR_DBFS,
    Fingerprints,
    PcmFormat,
    QueryMatch,
    density_subset,
    pcm_dbfs,
    pcm_to_wav,
    sample_stats,
    stream_holes,
)
from .history import (
    MIN_UNKNOWN_SECONDS,
    OUTCOME_CONFIRMED,
    OUTCOME_NOT_CONFIRMED,
    OUTCOME_PREDICTED,
    PlayRecord,
    PlayUpdate,
)
from .musicbrainz import is_musicbrainz_number
from .noise_floor import DEFAULT_FLOOR_DBFS, NoiseFloor
from .recognition import NoMatch, RecognitionError, hit_timecode
from .speed_calibration import SpeedCalibration, edge_speeds, wall_clock

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine, Iterable, Iterator
    from contextlib import AbstractContextManager

    from .collection import CollectionTrack, RecordSource
    from .database import FingerprintDatabase, LocalLookup, MatchRow

# Window and cadence (seconds of passage audio).
SAMPLE_SECONDS = 12
LOCAL_INTERVAL_SECONDS = 6
# Faster than 12 s (0.11): an unidentified passage is also looked up before a full window is
# buffered, from EARLY_LOOKUP_FIRST_SECONDS every EARLY_LOOKUP_INTERVAL_SECONDS, on all of its
# audio so far. The normal schedule (12 s, then every 6 s) and AudD's are unchanged. Short
# windows are never stored as references (the 12 s window covers them). Equal to SAMPLE_SECONDS
# switches it off. Chain run from an empty DB (2026-11-27, 63 recordings): at 4 and 8 s, 130 of
# 290 local identifications came before 12 s (52 at 4 s), 2 AudD calls fewer, the highest
# accidental vote and the needle-drop test unchanged; 3/6/9 s and 6 s alone cost 2 needle drops.
EARLY_LOOKUP_FIRST_SECONDS = 4.0
EARLY_LOOKUP_INTERVAL_SECONDS = 4.0
LEARN_INTERVAL_SECONDS = 6  # 12 s windows every 6 s: overlap is intentional (replay coverage)
# Stop learning a passage after this long. Guards against learning the next track under
# the current identity on records without audible gaps between tracks. When the song's start is
# exact and its length known, the end guard (below) stops learning at the right moment, so a long
# track (an 18-minute suite, 2026-11-19) is learned whole, up to MAX_LEARN_SECONDS_KNOWN_END.
MAX_LEARN_SECONDS_PER_PASSAGE = 600
MAX_LEARN_SECONDS_KNOWN_END = 1800
# Gapless guard: once a passage is identified, AudD's timecode (the song position at the end of
# the sample, 1 s resolution) or the time shift of a local match, plus the track's duration, tell
# when the track should end in passage time. Learning stops TRACK_END_GUARD_SECONDS before that
# moment, and if no silence gap came TRACK_END_GUARD_SECONDS after it, the passage is closed anyway
# (a soft boundary) and a new, unidentified one starts. The audio in between is never learned, so
# on records without gaps the next track is not learned under this one. Early lookup windows that
# start before the song did (a passage that began on the previous track) are not stored either;
# that check allows SONG_START_TOLERANCE_SECONDS for the timecode's 1 s resolution.
TRACK_END_GUARD_SECONDS = 5
# A song identified when it already plays longer than its catalogue length (0.3, 2026-12-23): the
# length may be another edit's, or the name wrong (Live In Paris 2026-12-22: "Careless Whisper"
# locked in on side A). The service is asked whether it still plays, again this much later while
# it gives no answer, at most this often; the next song needs its name twice (applause on a live
# record sounds like another track); a confirmed same song learns on without an end guard.
LENGTH_CHECK_AGAIN_SECONDS = 30.0
LENGTH_CHECK_ATTEMPTS = 20
LENGTH_CHECK_TAIL_SECONDS = 8.0  # the sample still held the song's own end: ask again this soon
PREDICTION_CHECKS = 4  # a predicted track is asked about again after no answer, this often
SONG_START_TOLERANCE_SECONDS = 2
# Self-correction on gapless/live records (2026-11-19): AudD's length is often another edit (on a
# live LP 10-30 s too long). Once the session has had a soft boundary, learning stops this far
# before the expected end unless the length was measured on this record. When the next track's
# song start is known, the previous play is trimmed to its real end and that length is observed;
# a length seen twice (within the tolerance) replaces AudD's. A real silence gap also gives an
# observed length; a digital dropout (exact zeros, -120 dBFS) does not.
UNCERTAIN_END_GUARD_SECONDS = 20
# An unidentified passage after a soft boundary that ends in a real gap within this many seconds
# is taken as the rest of the previous track (see _soft_boundary_tail).
SOFT_TAIL_MAX_SECONDS = 30
OBSERVED_LENGTH_TOLERANCE_SECONDS = 3.0
# A length that ended at the next song's exact start (a soft boundary corrected afterwards, no
# threshold involved) pairs within this wider tolerance: on a live record such an end lies
# somewhere in the applause. George Michael Live In Paris (2026-12-06): One More Try measured 330.0
# and 333.6 s (AudD 396 s), 3.6 s apart, so not adopted, and the next title came 63 s late. Pairs
# of such lengths in all recordings (n=23): 19 within 1 s, then 2, 4, 5 s and two at 90 s (a
# misnamed play); a lifted needle gives a gap length and keeps the 3 s tolerance.
OBSERVED_TAIL_LENGTH_TOLERANCE_SECONDS = 6.0
# A lifted needle also ends in a real gap and so gives an observed length, but it is only noted:
# adopting needs two observations within the tolerance. A rule that ignored gaps far before the
# expected end (2026-11-19) blocked a real correction (Barry White, 188 s twice, AudD 280 s) in the
# overnight ablation, so it was removed again (2026-11-20).
DROPOUT_DBFS = SILENCE_FLOOR_DBFS + 1
# Stream dropouts: the Sendspin input sometimes delivers ~2 s of exact digital zeros in the middle
# of a track (5x on 2026-11-19 morning). A turntable never produces exact zeros (the needle and
# preamp hiss sit around -55..-80 dBFS), so such a run does not count as a gap: the passage
# continues. Only a longer run (the source stopped sending audio) becomes a gap.
DROPOUT_MAX_SECONDS = 10.0
# ...or this long inside an identified passage: when the source reconnects (Wi-Fi, 2026-11-20/21)
# MA delivers 10-26 s of zeros and the same song goes on; at 10 s every reconnect split the track
# into a new passage (Spaceman in 4 pieces). 30 s was still too short (2026-11-25, user's test):
# Wi-Fi off ~25 s gave ~32 s of zeros (reconnecting adds 5-10 s), so the passage closed and the
# rest of the song went unrecognized. A source that really stopped closes 50 s later.
RECONNECT_MAX_SECONDS = 60.0
# Published instead of a track when the shown track has clearly ended: a new passage plays and its
# first lookup did not identify it (user's wish 2026-11-19; during a gap the last track stays).
# The provider reports the source's own placeholder metadata for it.
PLACEHOLDER = "placeholder"
# A silence this long (the side or the record has ended) also withdraws the shown track; shorter
# gaps between tracks keep it, so the title does not flicker. 12 s (30 s until 0.12, user's choice
# 2026-12-04): of 565 track changes within a side in the recordings, the silence lasted >= 12 s in
# 6 % (Coldplay True Love -> Midnight ~23 s); those show the source for a few seconds instead.
WITHDRAW_AFTER_SILENCE_SECONDS = 12.0
# A track recognized locally without a stored length gets one extra AudD request (from
# AUDD_FIRST_ATTEMPT_SECONDS into the passage, at most this many per passage) just to learn its
# length and the song position (user's choice, 2026-11-19: the extra requests are fine). Only a
# hit with the same track key (or alias) is used; another name is ignored (local wins). Once AudD
# names the track but reports no length, it is never asked again (LENGTH_CHECKED; until 0.12 it
# was asked at every play: 2 of 296 tracks on 2026-12-05, for which AudD has no length).
MAX_DURATION_CHECKS_PER_PASSAGE = 2
# A track learned from Shazam carries an Apple Music id. When it has no length yet, the length is
# asked from Apple's public catalogue for that id (0.1.2): free, no Shazam request. Until 0.1.2 the
# catalogue was asked in the wrong storefront, so 18 of 103 learned tracks had no length and every
# local play of them spent up to two Shazam requests on a length Shazam never gives.
# Exact song start for locally recognized plays (0.11, 2026-11-28): a local hit only knows where
# the song started when an earlier play of it has a stored start. On a live record without them,
# one needle drop (or starting mid-song) made every following soft boundary minutes late, and it
# never healed (known tracks never ask AudD). So a locally recognized track whose position is
# still uncertain this long after it was identified asks AudD once for its timecode (at most
# MAX_POSITION_CHECKS_PER_PASSAGE tries); the start is stored, so later plays are positioned too.
# After a gap AudD's far start is distrusted as before (another edit?) unless the local evidence
# put the song start at the same moment; otherwise the needle-drop end check takes over.
# Measured 2026-11-28: chain run from an empty DB (every first play learned via AudD, so starts
# are stored) +0 AudD calls, same names and needle drops; regression over the old session DBs
# +3.6 % calls (old plays without stored starts, one-off per track in real use); on the Father
# Figure needle drop the soft boundary moved from 08:13:55 to 08:11:04, when B2 really began.
# 24 s leaves the evidence time to decide the position on its own first (Ink: 19 s).
# 5 tries (2 until 0.13): AudD often misses live recordings, and the position check is the only
# way their plays get a start. Measured 2026-12-05 over all 102 recordings (432 passages): after
# misses, AudD's next try still hit 22 % (2nd), 35 % (3rd), 30 % (4th), 23 % (5th), then 5-8 %.
# The extra requests are rare: once per track until AudD answers, only for a local hit whose
# position is uncertain (7 position checks in a week of listening).
POSITION_CHECK_DELAY_SECONDS = 24.0
MAX_POSITION_CHECKS_PER_PASSAGE = 5
POSITION_AGREEMENT_SECONDS = 3.0
# An AudD hit whose timecode puts the song start far before a passage that began after a gap is
# usually right (a needle drop, another edit: 4 of 7 cases 2026-11-20..23) but can be another track
# that shares the audio: Coldplay's Always In My Head named "O" twice, whose hidden reprise has
# the same intro. Such a title is shown at once and asked once more a little later (at the speed
# of the hit); another track with a plausible song start then replaces it. About 4 % of AudD hits.
MAX_TITLE_CHECKS_PER_PASSAGE = 1
# Until the check answers, the doubted title's windows are kept, not learned (0.1.2): a check that
# got no answer (Shazam refusing, AudD no match) left Kurt Vile D1 learned for 2.5 minutes under a
# Shazam upload of an unrelated 14-minute mix (2026-12-12). Of 16 doubted titles 2026-12-10..13,
# 11 were confirmed, 1 corrected, 1 never answered (that mix). An unanswered check is asked again
# at the service's cadence, at most this many times in all; a passage that ends still in doubt is
# not learned.
MAX_UNANSWERED_TITLE_CHECKS = 3
# The same far timecode is also a real needle drop (Olivia Dean, 2026-11-24: needle at 2:09, AudD
# right, but the next track played 2.5 min under the old name because no gap came). So AudD is
# asked once more when its own timecode says the song ended: the sample then starts this many
# seconds after that moment (a full window past it). Another title there is a soft boundary at
# the new song's start; the same title means the timecode was another edit's. One request.
END_CHECK_DELAY_SECONDS = 15
# AudD misses a 12 s sample now and then (Olivia Dean, 2026-11-24: the one end check got no match):
# the check is tried this many times in all, AUDD_MIN_INTERVAL_SECONDS apart, until AudD answers.
END_CHECK_ATTEMPTS = 3
# A real gap this close to the end such a timecode implies confirms it without asking (Tom Odell,
# 2026-11-24: implied end 97 s, gap at 93 s): the song start is stored and the length observed.
NEEDLE_DROP_END_TOLERANCE_SECONDS = 10.0
# The next song is often known locally (George Michael Live In Paris B, 2026-12-06: AudD was right
# about Father Figure's needle drop at -102 s, the end check at 260 s got no match and the next try
# named One More Try 36 s later, so the title changed 57 s late). So the learned windows ending
# from FROM to UNTIL seconds after the implied end are also looked up locally: another track that
# is accepted there (strong, or time-consistent) and whose song start lies within
# NEEDLE_DROP_END_TOLERANCE_SECONDS of the implied end confirms the needle drop without AudD.
LOCAL_END_CHECK = True
LOCAL_END_CHECK_FROM_SECONDS = 6
LOCAL_END_CHECK_UNTIL_SECONDS = 60
LOCAL_END_CHECK_CANDIDATES = 3  # other tracks with the most shared hashes, judged per window
# Lookup fingerprints of a still-unknown passage are kept (at most this many windows, i.e.
# the first ~10 minutes) and stored as references once the passage is identified, so the
# start of a track is learned too even when identification only succeeds later. 20 (~2 min)
# until 2026-12-10: a passage the record context names afterwards (between two known tracks,
# or at the side's end) is then learned whole, not only its first 2 minutes.
MAX_EARLY_WINDOWS = 100

# Record context (Discogs collection, 2026-12-10, user's decisions): once a passage is identified
# and its track is on a record in the user's collection, the next track on that side is shown as
# soon as the following passage starts after a real gap, but only when this track really ended:
# the passage played its length within a tolerance. A lifted needle, a quiet
# part that split a song or a needle drop gives no prediction. Discogs' lengths are not scaled by
# the AudD speed calibration (see _played_length). A length measured here is compared
# +-10 s; a nominal one (Discogs, AudD) may end up to 15 s early: over 624 live passages (251
# tracks, 2026-12-10) the measured end was median 3 s and p10 13 s before the speed-corrected
# nominal end, and p95 0 s after it (the end is where the fade-out drops below the silence
# threshold, a nominal length runs to the last sample). Lengths: measured > Discogs > AudD.
RECORD_LENGTH_TOLERANCE_SECONDS = 10.0
RECORD_NOMINAL_EARLY_SECONDS = 15.0
# with only the recognition service's length (another release's edit): this much shorter still
# counts as played to its end (see _played_its_length)
SERVICE_LENGTH_SHORTER_FRACTION = 0.15
# A silence this long ends the side (the record is turned over or another goes on): the context
# is dropped and the next side waits for a recognition (user, 2026-12-10). 12 s until 2026-12-10:
# between two tracks of one side 160 of 896 live silences were 12 s or longer (I Write The Songs:
# 14 s before C5, so C5 was not predicted); a recording splits at 30 s, a side change.
RECORD_SIDE_END_SILENCE_SECONDS = 30.0
# ... but after the last track of a side (as the record says) this much silence already confirms
# it: the turntable may be stopped soon after it (12 s, the side end until 2026-12-10)
RECORD_LAST_TRACK_SILENCE_SECONDS = 12.0
# A predicted passage is not identified: local lookups go on (a local hit on another track wins),
# AudD is not asked, and its lookup windows are kept (up to this many, ~10 minutes) to be learned
# under the predicted track only once a real gap confirms it at the expected length.
MAX_PREDICTED_WINDOWS = 100
# A predicted track without a length on the record cannot be confirmed by its end. It is learned
# once the next passage is recognized as the track after it on the record (its neighbour; user,
# 2026-12-10); that next passage is not predicted, so it is recognized independently. Only a
# passage of at least this length (not a fragment) waits for its neighbour. The last track of a
# side is confirmed instead when the side ends after it (_confirm_at_side_end).
NEIGHBOUR_MIN_SECONDS = 60.0
# The next track also confirms the ones before it, afterwards (user, 2026-12-10, "I Write The
# Songs" side C: Shazam named C1 as a karaoke version and knew no C2). When a passage is found on
# one record at position k, the passages before it (real gaps, same side, no other passage between)
# are looked at, at most this many: an identified one that was not matched to the record becomes
# k-1 when its title is similar (or it was on several records, one of them this one); an
# unidentified one (>= NEIGHBOUR_MIN_SECONDS) between k and an identified k-2 is learned as k-1.
RECENT_PLAYS_LOOKED_BACK = 2
# A track that opens a side (the stream started, or audio resumed after a side end's silence, and
# the song started within this many seconds of it) on several records is shown from the one where
# it is the first track of a side (user, 2026-12-13, Jim Croce: Operator, B1 on The Definitive
# Croce that played, was shown from the record played most, where it is A2). Only shown: the play
# order or the length still decides, as for the record played most.
SIDE_START_MAX_INTO_SONG_SECONDS = 15.0
# metadata flag of a reported prediction (kept internally and in the logs, never shown)
PREDICTED = "predicted"
# A predicted play whose length does not fit the record's (user, 2026-12-10, after Percy Sledge B6:
# 170 s played, 186 s on Discogs) is not learned on the prediction alone:
# 1. one 12 s sample of it (the window ending at AUDD_FIRST_ATTEMPT_SECONDS, past most intros) is
#    sent to the recognition service once, at its end: a hit on the predicted track confirms it,
#    a hit on another track learns that one (the prediction was wrong, e.g. a skipped track);
# 2. without an answer (no token, no match, an error) the play is kept (its length and the 1/16
#    fingerprints of its first UNCONFIRMED_KEPT_WINDOWS windows). When the track is predicted
#    again, ends within OBSERVED_LENGTH_TOLERANCE_SECONDS of that length and shares at least
#    UNCONFIRMED_SAME_AUDIO_VOTES time-consistent hashes with it, the record's name is followed:
#    the same place on the record (after a recognized or confirmed track), the same length and the
#    same music twice. The length is then adopted as this record's (two observations).
UNCONFIRMED_KEPT_WINDOWS = 20  # ~2 minutes
UNCONFIRMED_DENSITY_DIVISOR = DENSITY_DIVISOR  # kept at 1/16 (fast-start windows are 1/4)
# Time-consistent shared hashes between two whole plays (bins of this width, two adjacent bins).
# Within one passage genuine clusters reached 6-21 after 18-24 s and accidental ones <= 3 over whole
# passages (docs/measurements/2026-11-18-time-consistent.md); two whole plays share far more.
UNCONFIRMED_SAME_AUDIO_VOTES = 12
UNCONFIRMED_SHIFT_BIN_SECONDS = 0.3

# AudD cadence per unknown passage. The first attempt waits for 24 s of audio: in real vinyl
# tests AudD missed the first 12 s (intro) of every track (6/6) and matched 30-42 s, while
# local lookups still start at 12 s. Then 30 s between the first attempts and 90 s after that,
# to spare AudD requests (the point of local fingerprints). The cap is high enough (20, ~27 min)
# that a long unidentified passage on a live or gapless record, which can hold several tracks,
# keeps a chance every 90 s (the old cap of 8 left the next tracks without AudD, 2026-11-19).
# "Thorough" (advanced setting, user's testing): every 30 s, cap 40.
AUDD_FIRST_ATTEMPT_SECONDS = 24
AUDD_FAST_ATTEMPTS = 3
AUDD_FAST_INTERVAL_SECONDS = 30
AUDD_SLOW_INTERVAL_SECONDS = 90
AUDD_MAX_ATTEMPTS_PER_PASSAGE = 20
AUDD_THOROUGH_MAX_ATTEMPTS = 40
# Stream-wide: never two AudD calls closer than this, whatever the passages do.
AUDD_MIN_INTERVAL_SECONDS = 30
# Speed correction per attempt (2026-11-20, Barry White singles in the AudD dashboard): AudD holds
# several uploads of one recording, mastered ~1-2 % apart in speed, and accepts a sample only within
# ~±0.5-1 % of the one it matches, so no single correction finds them all. Retries therefore go
# through these offsets (in AUDD_SPEED_STEP_PERCENT steps) from the configured correction: the
# setting itself every other attempt (a miss from a scratch or a stream hole gets a second chance),
# slower first (most hits so far were on the slow side). 0 % steps switch it off.
AUDD_SPEED_STEP_PERCENT = 1.0
AUDD_SPEED_PATTERN = (0, -1, 0, 1)
# Stream-wide exponential backoff, only for real HTTP/network/API failures.
# When AudD is due but the latest local lookup already points at a known track (a candidate with
# >= POSTPONE_MIN_VOTES), wait one more lookup for local confirmation instead of spending an AudD
# call. At most MAX_AUDD_POSTPONES times per passage. Offline on real vinyl (Barry White replay):
# genuine candidates at 24 s had 3 votes, accidental ones up to 2, so 2 postponed for nothing.
# Raised to 4 (2026-11-27, user's choice): in the live logs since 2026-11-20 a 3-vote postponement
# led to a local identification ~5 times in 76 and delayed ~58 AudD identifications by 6-12 s; a
# chain run over 66 recordings: postponements 119 -> 25, those tracks ~6 s sooner, +5 AudD calls
# (+1.2 %), no extra wrong name, needle drops unchanged. (The soft-tail rule below shares it.)
POSTPONE_MIN_VOTES = 4
MAX_AUDD_POSTPONES = 2
# Stream holes (runs of exact digital zeros: audio lost between source and MA) can defeat AudD. In
# 318 real AudD samples (2026-11-19..23) of tracks AudD knows, the hit rate was 64 % with no hole,
# 60 % with 1, 44-58 % with 2-4 and 25 % with 5 or more (1 of 4). A sample with at least
# AUDD_HOLES_TO_WAIT holes waits for the next window (6 s later), at most AUDD_MAX_HOLE_SKIPS times
# in a row. Waiting for any hole (first version, same day) cost 12 s on a third of the tracks in the
# regression and rarely found a clean window: holes come in bursts.
AUDD_HOLE_MIN_SECONDS = 0.002
AUDD_HOLES_TO_WAIT = 5
AUDD_MAX_HOLE_SKIPS = 1
# "Fast start": windows that end within the first fast_start_seconds of a passage are
# fingerprinted at 1/4 instead of 1/16 (a superset), when learning and when looking up, so a
# known track is recognized sooner from its start. Costs disk space; off unless configured.
FAST_START_DENSITY_DIVISOR = 4
AUDD_INITIAL_BACKOFF_SECONDS = 60
AUDD_MAX_BACKOFF_SECONDS = 900

# Local match acceptance. A strong candidate identifies at once; a credible one must be the
# same track on consecutive attempts. Random collisions mostly give 1-3 votes; the best wrong
# track of a lookup is the maximum over the whole database, so it grows (slowly) with every
# record learned: offline max 4 over all recent recordings, and on 2026-11-21 one live lookup gave
# a wrong track 5 votes (Percy Sledge shown as Kurt Vile). Strong needs 6: the 5-vote genuine hits
# (6 of ~70 offline) are then accepted a lookup later (the overnight ablation saw no difference).
STRONG_VOTES = 6
STRONG_RATIO = 0.60
# ...and those votes must come from at least this many distinct moments (query frames) of the
# window: Panako makes several hashes per anchor peak, so 7 votes can be one accidental 46 ms
# resemblance (2026-11-27, live: Crying In The Rain shown as Jim Croce after 4 s, all 7 votes from
# one frame). 0 switches it off. 2 (user's choice): regression over all recordings fixed that hit
# and made 3 genuine hits a lookup later; chain run: 60 of 65 hits at 4 s stay there, needle drops
# 1 better, +2 AudD calls (+0.5 %). 3 and 4 cost more and gained nothing.
STRONG_MIN_MOMENTS = 2
CONFIRM_VOTES = 3
CONFIRM_RATIO = 0.60
CONFIRMATIONS_REQUIRED = 2
# ...and together those windows must hold this many distinct hashes at one time shift (the
# track's time-consistent cluster). A live false hit (2026-11-19: a Kurt Vile track identified as
# a Barry White track) had 3 votes on two lookups but a cluster of only 3. Genuine confirmed hits
# measured on all recordings: clusters of 6 and 7.
CONFIRM_COHERENT_VOTES = 5
# Time-consistent evidence: on a new play of a record only 2-4 votes per window repeat (vinyl
# differs a little every play), so the votes of every lookup of a passage add up per (track,
# reference passage), but only those at the same absolute time shift between this passage and the
# earlier play. Genuine replays stay within +-0.15 s over minutes; accidental hits fall at random
# shifts. Offline on three real sessions (2026-11-18): genuine 6-21 votes after 18-24 s, accidental
# at most 3 over whole 4-5 minute passages (30-51 lookups). A hash counts once per cluster.
# Every lookup is another chance for an accidental cluster, so the bar rises with the number of
# lookups: max(6, 5 + lookups/6) votes (6 up to 1 minute, 10 after 3 minutes). Measured
# 2026-11-19 on all 12 recordings replayed without AudD (no token): accidental clusters reached
# 6 votes after 30 lookups (a false "Easy Lover" that poisoned the DB) and 5 votes from 120 s on;
# this rule rejects all 217, keeps every genuine time-consistent hit up to 168 s (median 18 s),
# with at least 2.3 votes margin to the closest accidental cluster.
COHERENT_VOTES = 6
COHERENT_VOTES_BASE = 5
COHERENT_LOOKUPS_PER_EXTRA_VOTE = 6
COHERENT_LOOKUPS = 2  # from at least this many lookups (a single window is judged above)
# A lookup counts towards those lookups only when it found hashes of the cluster that no earlier
# lookup had found: a later window that contains an earlier one (the early lookups at 4 and 8 s
# hold all audio so far) finds the same accidental hashes again, which is no confirmation. The
# regression of 2026-11-27 had 2 false hits that way (3 and 5 identical votes at 4/8 s and 8/12 s).
COUNT_NEW_HASHES_ONLY = True
# ...and at least this many of those votes must come from ordinary (1/16) fingerprints: the dense
# ones of fast start (1/4) make more accidental votes. Measured 2026-11-22 by looking up 318
# recorded tracks in a database without them: 7 false hits, all with 6-7 votes at 18-42 s and at
# most 3 ordinary ones; with 4 none, and no genuine hit lost (24 of 240 came 15 s later on average).
COHERENT_ORDINARY_VOTES = 4
# ...unless the cluster is this big anyway: the largest accidental cluster in all recordings had 8
# votes, genuine replays of a first play learned densely reach 11-12 at 26-32 s (Everly Brothers,
# 2026-11-23); with this, 0 false hits and 21 (not 24) of 240 genuine ones later than before.
COHERENT_LARGE_VOTES = 10
# A single lookup is enough for a cluster this big (with the ordinary votes above): Ink at 14 s had
# 58 time-consistent votes but a ratio of 0.557 and waited a lookup (2026-11-22). Simulated on 410
# passages (2026-11-23): 10 known tracks 6 s sooner, no extra false hit; the largest cluster of a
# really different track had 9 votes.
COHERENT_SINGLE_LOOKUP_VOTES = 20
COHERENCE_BIN_SECONDS = 0.05
COHERENCE_BINS = 3  # a cluster spans +-3 bins: +-0.15 s (+ quantization)

# Keep the references of at most this many plays per part of a track (the current one included),
# so a 5-minute track keeps as many plays as a 3-minute one (a reference cap of 60 left long tracks
# with a single play): ~1 MB per 3-minute track. Counted per song position, not per play: an older
# play goes only when newer plays cover all but MIN_UNIQUE_COVERAGE_SECONDS of it this many times,
# so a needle drop mid-song never evicts the play that holds the start (2026-11-19: two drops in
# Foreigner Suite removed both full plays).
MAX_PLAYS_PER_TRACK = 2
# A passage the stored plays recognized themselves (a local identification with an exact song
# start) does not learn the parts of the song that MAX_PLAYS_PER_TRACK plays with a stored song
# start already cover: learning fingerprinted a 12 s window every 6 s for the whole of every known
# track (~0.6 s of CPU each on the HA Blue, 2026-11-24), only for prune_track to drop the oldest
# play again. An AudD identification still learns everything: the stored plays did not recognize
# this audio (another pressing, a worn stylus, another speed) (user's choice, 2026-11-26).
SKIP_LEARNED_PARTS = True
MIN_UNIQUE_COVERAGE_SECONDS = 30
# Where in the song a local match is. A loop-based track repeats itself, so a weak match can be
# right about the track and wrong about the position (2026-11-19, Hard Day: song start -195 s
# instead of +2 s, which gave a false soft boundary mid-song). A passage that began after a real
# gap normally begins with its song: a weak position (fewer than RELIABLE_POSITION_VOTES in its
# cluster) that puts the song start more than LOCAL_START_PRIOR_SECONDS before the passage start
# is not trusted; the song is assumed to start with the passage (not exact: nothing is stored
# or trimmed). Measured on 45 local hits of all recordings: genuine starts after a gap -9..+1 s.
LOCAL_START_PRIOR_SECONDS = 15
RELIABLE_POSITION_VOTES = 12
# ...but kept after all when the gap at the end of the passage comes where that start and the
# track's length put the song's end (0.13; merged with the service's case in _confirm_start_by_gap): the song
# end may come up to LOCAL_START_END_EARLY_SECONDS before (a fade-out reaches the silence
# threshold before the stored length) or LOCAL_START_END_LATE_SECONDS after. Measured 2026-12-05
# on the 31 distrusted local starts of all recordings: 10 gaps came -8.9..-0.2 s from that end
# (9 within -6..+3); the nearest others at -12 and -13 s (mostly lifted needles of a test). The
# start is stored for this play (later plays are positioned by it); no length is observed from
# it (the length decided the fit).
LOCAL_START_END_EARLY_SECONDS = 6.0
LOCAL_START_END_LATE_SECONDS = 3.0
# Decide the position later (2026-11-20, needle drops in Foreigner Suite: all three positions were
# right but too weak to trust at the first hit): after a local identification without an exact
# song start, every learned window is also looked up for up to LATER_POSITION_LOOKUPS windows. The
# shared hashes with plays whose song start is stored add up per song start (all those plays vote
# together); a song start is adopted once its cluster has RELIABLE_POSITION_VOTES from at least
# CONFIRMATIONS_REQUIRED lookups and POSITION_LEAD_FACTOR times the votes of any cluster more than
# POSITION_RIVAL_SECONDS away (a song that repeats itself makes rival clusters: no decision).
LATER_POSITION_LOOKUPS = 20
# a passage after a gap whose AudD song start matches the play before the gap: the same song
CONTINUATION_TOLERANCE_SECONDS = 5
# A local hit after a gap that split this same song (Hard Day's quiet moment at 0:25, 2026-11-21):
# the song goes on where the play before the gap was, which a loop-based song can contradict with
# a stronger cluster elsewhere (decided at 3:43 instead of 0:25 live). The continuation is shown at
# once and adopted once positioned plays give it CONTINUATION_CONFIRM_VOTES; another position only
# after CONTINUATION_PATIENCE_LOOKUPS lookups without any support for it (a needle moved within
# the same song).
# A quiet moment inside a song resumes right after the gap is confirmed (Hard Day: 1 s after the
# close), a lifted needle later (the needle drops of 2026-11-20: ~3 s): only the former continues.
CONTINUATION_MAX_RESUME_SECONDS = 1.5
CONTINUATION_CONFIRM_VOTES = 3
# A length measured at a gap counts only once it is clear the gap was the song's end (2026-12-05):
# the same song right after it means a quiet moment inside the song (Foreigner Suite at 9:38 resumed
# after ~2 s, longer than CONTINUATION_MAX_RESUME_SECONDS, and noted 574 s for a 1074 s suite) or a
# needle lifted and put back (earlier or later in the song), whatever the silence lasted. Only when
# that play reached its expected end (within END_REACHED_SECONDS; a fade-out ends sooner with a
# higher silence threshold) was it a full play that is now played again. A silence longer than
# PENDING_LENGTH_MAX_SILENCE_SECONDS (a side or record change), the next passage ending
# unidentified, or another song settles it as an end.
PENDING_LENGTH_MAX_SILENCE_SECONDS = 20.0
END_REACHED_SECONDS = 30.0
# A soft boundary followed by the same song from (about) the same song start: one play that ran
# past its stored AudD length (another edit). Within this many seconds of the previous play's start.
CONTINUED_PLAY_SECONDS = 10.0
# A passage after a gap that continues the same song (its song start matches the play before the
# gap) is one play with it: the history keeps one entry that grows, not one per part (user,
# 2026-12-17: Tom Odell's Sense showed three times after two quiet moments; Private Investigations
# B2 twice, 2026-12-13). Only when the silence was at most this long (longer: a side change).
REJOIN_MAX_SILENCE_SECONDS = 20.0
# A play without an exact start (its passage began after a quiet intro, below the silence
# threshold) is continued by a part whose exact position puts the song start at most this long
# before that play's passage began (Sense: a ~26 s quiet intro, 2026-12-18).
QUIET_INTRO_MAX_SECONDS = 60.0
CONTINUATION_PATIENCE_LOOKUPS = 5
POSITION_LEAD_FACTOR = 2
POSITION_RIVAL_SECONDS = 5
# A 12 s window at 6.25% density holds ~260 landmarks on real vinyl (9-390 measured). A window
# far above that means abnormal input (noise, a broken source); it is not stored, so such a
# source cannot blow up the database.
MAX_LANDMARKS_PER_REFERENCE = 2000
# the start floor of a quiet source is logged once it is this far below the default floor
QUIET_START_LOG_DB = 3.0


@dataclass(frozen=True)
class GapSettings:
    """Silence detection thresholds (validated on the real Sendspin turntable setup)."""

    silence_dbfs: float = -45.0
    resume_dbfs: float = -35.0
    min_gap_seconds: float = 2.0


class GapEvent(Enum):
    """Transition reported by GapDetector."""

    GAP = "gap"
    RESUME = "resume"


class GapDetector:
    """Hysteresis silence detector over chunk levels."""

    def __init__(self, settings: GapSettings, noise_floor: NoiseFloor | None = None) -> None:
        """Start outside a gap; with noise_floor its thresholds replace the fixed ones."""
        self.settings = settings
        self.noise_floor = noise_floor
        self.in_gap = False
        self.silence_seconds = 0.0
        # in a gap: how long the level has been above silence (but below resume) without
        # dropping back: a quiet intro of the next song (2026-12-10, Percy Sledge Sudden Stop: the
        # passage opened 25 s into the song). Kept after a resume until the next gap.
        self.intro_seconds = 0.0

    @property
    def silence_dbfs(self) -> float:
        """Return the level at or below which audio counts towards a gap."""
        if self.noise_floor is not None:
            return self.noise_floor.silence_dbfs
        return self.settings.silence_dbfs

    @property
    def resume_dbfs(self) -> float:
        """Return the level at or above which audio ends a gap."""
        if self.noise_floor is not None:
            return self.noise_floor.resume_dbfs
        return self.settings.resume_dbfs

    def update(self, level_dbfs: float, chunk_seconds: float) -> GapEvent | None:
        """Feed one chunk level; return a transition if one happened."""
        if level_dbfs <= self.silence_dbfs:
            self.silence_seconds += chunk_seconds
            self.intro_seconds = 0.0
            if not self.in_gap and self.silence_seconds >= self.settings.min_gap_seconds:
                self.in_gap = True
                return GapEvent.GAP
            return None
        if self.in_gap and level_dbfs < self.resume_dbfs:
            self.intro_seconds += chunk_seconds
        if level_dbfs >= self.resume_dbfs:
            self.silence_seconds = 0.0
            if self.in_gap:
                self.in_gap = False
                return GapEvent.RESUME
        elif not self.in_gap:
            # In-between level while playing: a quiet moment, not silence.
            self.silence_seconds = 0.0
        return None


class Decision(StrEnum):
    """Outcome of judging a local candidate."""

    ACCEPT_STRONG = "accepted (strong)"
    ACCEPT_CONFIRMED = "accepted (confirmed)"
    ACCEPT_COHERENT = "accepted (time-consistent)"
    PENDING = "pending confirmation"
    REJECT = "rejected"

    @property
    def accepted(self) -> bool:
        """Return whether this decision identifies the track."""
        return self in (
            Decision.ACCEPT_STRONG,
            Decision.ACCEPT_CONFIRMED,
            Decision.ACCEPT_COHERENT,
        )


@dataclass
class MatchConfirmer:
    """
    Judge the best single window of each lookup.

    Two ways to accept: one strong window, or the same track credible on consecutive lookups.
    Evidence spread over many lookups is judged by TimelineEvidence.
    """

    pending_track_id: int | None = None
    pending_count: int = 0
    # (track_id, votes) of the latest lookup's best candidate, None after a miss
    latest: tuple[int, int] | None = None

    def reset(self) -> None:
        """Forget everything (after an identification)."""
        self.pending_track_id = None
        self.pending_count = 0
        self.latest = None

    def record_miss(self) -> None:
        """Register a lookup without any candidate: it breaks a consecutive run."""
        self.pending_track_id = None
        self.pending_count = 0
        self.latest = None

    def consider(self, candidate: QueryMatch) -> Decision:
        """Judge one candidate."""
        self.latest = (candidate.track_id, candidate.best_votes)
        if (
            candidate.best_votes >= STRONG_VOTES
            and candidate.ratio >= STRONG_RATIO
            and (candidate.moments is None or candidate.moments >= STRONG_MIN_MOMENTS)
        ):
            self.reset()
            return Decision.ACCEPT_STRONG
        if candidate.best_votes >= CONFIRM_VOTES and candidate.ratio >= CONFIRM_RATIO:
            if self.pending_track_id == candidate.track_id:
                self.pending_count += 1
            else:
                self.pending_track_id = candidate.track_id
                self.pending_count = 1
            if self.pending_count >= CONFIRMATIONS_REQUIRED:
                self.reset()
                return Decision.ACCEPT_CONFIRMED
            return Decision.PENDING
        self.pending_track_id = None
        self.pending_count = 0
        return Decision.REJECT


# Where a track length came from (TrackLength.source): the record's own length (Discogs, own
# records), one measured twice at real gaps on this turntable, or the recognition service's /
# Apple's catalogue length (in the recording's time; maybe another edit's).
LENGTH_RECORD = "record"
LENGTH_OBSERVED = "observed"
LENGTH_SERVICE = "service"


@dataclass(frozen=True)
class TrackLength:
    """A track length and its source; chosen in one place (_song_length, or the record's)."""

    seconds: float
    source: str

    @property
    def turntable_time(self) -> bool:
        """
        Return whether it is in this turntable's time: measured here or the record's own.

        Such a length gets no speed factor and is trusted for a soft boundary; the service's
        length is scaled and, when the song already ran past it, checked (_check_past_length).
        """
        return self.source != LENGTH_SERVICE


@dataclass(frozen=True)
class Coherence:
    """The strongest time-consistent cluster of evidence in a passage."""

    track_id: int
    reference_passage_id: str
    votes: int  # distinct hashes at (about) one time shift
    lookups: int  # lookups that contributed to them
    latest_votes: int  # of which found by the newest lookup
    shift_seconds: float  # reference passage time minus this passage's time
    ordinary_votes: int = 0  # of the votes, those from ordinary (not only dense) fingerprints


@dataclass(frozen=True)
class SongPosition:
    """Where the song started in this passage, from evidence against positioned plays."""

    start_seconds: float  # passage time of the song start
    votes: int  # distinct (play, hash) pairs at (about) this song start
    lookups: int
    rival_votes: int  # the strongest cluster more than POSITION_RIVAL_SECONDS away

    @property
    def decisive(self) -> bool:
        """Return whether this position is strong and clearly ahead of any other."""
        return (
            self.votes >= RELIABLE_POSITION_VOTES
            and self.lookups >= CONFIRMATIONS_REQUIRED
            and self.votes >= POSITION_LEAD_FACTOR * self.rival_votes
        )


# Evidence work the engine runs in a worker thread (named functions: the loop watcher times them
# by name, and tests/conftest.py checks that they never run on the event loop).
def evidence_add(  # noqa: PLR0913, PLR0917 - positional for run_blocking
    evidence: TimelineEvidence,
    query: Fingerprints,
    rows: list[MatchRow],
    start: float,
    new_lookup: bool,  # noqa: FBT001 - positional for run_blocking
    dense: bool,  # noqa: FBT001
) -> None:
    """Add one lookup to the evidence (see TimelineEvidence.add)."""
    evidence.add(query, rows, start, new_lookup=new_lookup, dense=dense)


def evidence_best(
    evidence: TimelineEvidence, track_id: int | None, min_ordinary: int, large: int | None
) -> Coherence | None:
    """Return the strongest cluster (see TimelineEvidence.best)."""
    return evidence.best(track_id, min_ordinary, large)


def other_tracks(rows: list[MatchRow], exclude: int, limit: int) -> list[int]:
    """Return the tracks with the most shared-hash rows in a lookup, apart from exclude."""
    counts = Counter(row.track_id for row in rows if row.track_id != exclude)
    return [track_id for track_id, _ in counts.most_common(limit)]


def same_audio_votes(
    first: list[tuple[float, Fingerprints]],
    second: list[tuple[float, Fingerprints]],
    window_seconds: float,
    frame_seconds: float,
) -> int:
    """
    Return how many distinct hashes two plays share at one time shift (the same music).

    Each list holds (window end, fingerprints) in its own passage's time. A hash's time is its
    window's start plus its position; overlapping windows repeat a hash at the same time, so a
    hash counts once per shift. Shifts are binned (UNCONFIRMED_SHIFT_BIN_SECONDS) and the best
    two adjacent bins count together.
    """
    times: dict[str, set[float]] = {}
    for end, hashes in first:
        for fingerprint_hash, positions in hashes.items():
            times.setdefault(fingerprint_hash, set()).update(
                end - window_seconds + position * frame_seconds for position in positions
            )
    bins: dict[int, set[str]] = {}
    for end, hashes in second:
        for fingerprint_hash, positions in hashes.items():
            for earlier in times.get(fingerprint_hash, ()):
                for position in positions:
                    shift = earlier - (end - window_seconds + position * frame_seconds)
                    bins.setdefault(round(shift / UNCONFIRMED_SHIFT_BIN_SECONDS), set()).add(
                        fingerprint_hash
                    )
    return max(
        (len(hashes | bins.get(index + 1, set())) for index, hashes in bins.items()), default=0
    )


def evidence_release(evidence: TimelineEvidence, windows: list[tuple[float, Fingerprints]]) -> None:
    """Free a closed passage's evidence and lookup fingerprints (see TimelineEvidence.release)."""
    evidence.release()
    while windows:
        windows.pop()


def evidence_position(
    evidence: TimelineEvidence,
    track_id: int,
    song_starts: dict[str, Any],
    near: float | None,
    tolerance: float,
) -> tuple[SongPosition | None, int]:
    """Return the strongest song start and, with near, the votes of the one near it."""
    position = evidence.song_start(track_id, song_starts)
    support = evidence.votes_near(track_id, song_starts, near, tolerance) if near is not None else 0
    return position, support


# One shift bin of one play: its hashes, each followed by the lookups that saw it there as a bit
# mask (bit n = lookup n): (hash, mask, hash, mask, ...). A tuple of strings and ints, not a dict:
# Python's garbage collector stops tracking such a tuple, while it walks every dict on every full
# collection. A long unknown passage holds ~1 bin per shared hash (57,000 after 53 lookups of the
# Bee Gees live side, 2026-11-26): as dicts they made a full collection ~2x as slow (0.39 s
# stall on the HA Blue, 2026-11-25). Nearly every bin holds a single hash, so a scan is cheap.
Bin = tuple[str | int, ...]


def _with_lookup(seen: Bin | None, fp_hash: str, bit: int) -> Bin:
    """Return the bin with fp_hash marked as seen by the lookup of bit."""
    if seen is None:
        return (fp_hash, bit)
    for index in range(0, len(seen), 2):
        if seen[index] == fp_hash:
            return (*seen[: index + 1], cast("int", seen[index + 1]) | bit, *seen[index + 2 :])
    return (*seen, fp_hash, bit)


def _bin_pairs(seen: Bin) -> Iterator[tuple[str, int]]:
    """Yield (hash, lookups mask) of one bin."""
    return zip(
        cast("tuple[str, ...]", seen[0::2]), cast("tuple[int, ...]", seen[1::2]), strict=True
    )


def _passes(entry: tuple[int, int, int, int, int], min_ordinary: int, large: int | None) -> bool:
    """Return whether a counted cluster passes the filter (enough ordinary votes, or large)."""
    return entry[3] >= min_ordinary or (large is not None and entry[0] >= large)


def _strongest_center(
    counted: dict[int, tuple[int, int, int, int, int]],
    min_ordinary: int,
    large: int | None,
    centers: Iterable[int] | None = None,
    current: int | None = None,
) -> int | None:
    """
    Return the strongest cluster's center that passes the filter, the lowest center on a tie.

    With centers, only those and the current best are compared: enough when only those centers
    were recounted, because a cluster's counts only grow (see TimelineEvidence._count).
    """
    best = current
    best_rank = (*counted[current][:2], -current) if current is not None else (-1, -1, 0)
    for center in counted if centers is None else centers:
        entry = counted[center]
        if not _passes(entry, min_ordinary, large):
            continue
        rank = (entry[0], entry[1], -center)
        if rank > best_rank:
            best, best_rank = center, rank
    return best


class TimelineEvidence:
    """
    Add the shared hashes of every lookup of a passage up by (track, reference passage, shift).

    The shift of one shared hash is its time in the reference passage (window offset + stored
    position) minus its time in this passage (window start + query position). A real replay of
    the same audio keeps one shift; accidental collisions scatter.
    """

    def __init__(
        self,
        frame_seconds: float = PANAKO_FRAME_SECONDS,
        timed: Callable[[str], AbstractContextManager[None]] | None = None,
    ) -> None:
        """Start empty; frame_seconds is the duration of one fingerprint position step."""
        self.frame_seconds = frame_seconds
        # optional timing of this pure-Python work, which runs on the event loop
        self._timed = timed or (lambda _label: nullcontext())
        # the engine runs this work in a worker thread (it took up to ~90 ms on the HA Blue on
        # the event loop, 2026-11-25); the lock keeps two calls from interleaving
        self._lock = threading.Lock()
        self.lookups = 0
        # (track_id, reference passage) -> shift bin -> its hashes and the lookups that saw them
        # (see Bin): plain ints and tuples, not small sets or dicts that Python's garbage
        # collector must walk (full collections of ~0.5-0.9 s on the HA Blue, 2026-11-25)
        self._bins: dict[tuple[int, str], dict[int, Bin]] = {}
        # hashes only a dense (fast start) window holds, not an ordinary one
        self._dense_only: set[str] = set()
        # hashes of ordinary (not dense) lookups: one of them turning dense-only later would
        # change clusters counted before (never with real fingerprints: a safety net)
        self._ordinary_seen: set[str] = set()
        # Counted clusters per play and center: (votes, lookups, latest votes, ordinary votes,
        # lookup counted at), and the bins changed since. best() runs on the event loop after
        # every lookup; recounting every cluster each time grew to ~1 s on the HA Blue for a long
        # unknown passage (2026-11-24). A changed bin only changes the clusters around it.
        self._counted: dict[tuple[int, str], dict[int, tuple[int, int, int, int, int]]] = {}
        self._changed: dict[tuple[int, str], set[int]] = {}
        # per play and filter (min_ordinary, large): the center of its strongest cluster (None:
        # none passes), valid until the play is recounted; and the plays in a stable order
        self._play_best: dict[tuple[int, str], dict[tuple[int, int | None], int | None]] = {}
        self._order: list[tuple[int, str]] | None = None

    def add(
        self,
        query: Fingerprints,
        rows: list[MatchRow],
        query_start_seconds: float,
        *,
        new_lookup: bool = True,
        dense: bool = False,
    ) -> None:
        """Add one lookup (or, with new_lookup=False, another phase of the same lookup)."""
        with self._lock, self._timed("evidence add"):
            self._add(query, rows, query_start_seconds, new_lookup=new_lookup, dense=dense)

    def _add(
        self,
        query: Fingerprints,
        rows: list[MatchRow],
        query_start_seconds: float,
        *,
        new_lookup: bool = True,
        dense: bool = False,
    ) -> None:
        """
        Add one lookup (or, with new_lookup=False, another phase of the same lookup).

        dense tells that the query was fingerprinted at fast start's higher density.
        """
        if new_lookup or self.lookups == 0:
            self.lookups += 1
        if dense:
            new_dense = (
                query.keys() - density_subset(query, DENSITY_DIVISOR).keys() - self._dense_only
            )
            self._dense_only.update(new_dense)
            if not new_dense.isdisjoint(self._ordinary_seen):
                self._forget_counts()  # ordinary votes counted before may have changed
            # otherwise a new dense-only hash occurs only in this lookup's rows, whose bins are
            # marked changed below: no need to recount every play (it was, every fast-start
            # lookup, the biggest cost of best() on the event loop, 2026-11-25)
        else:
            self._ordinary_seen.update(query.keys())
        bit = 1 << self.lookups
        for row in rows:
            for query_position in query.get(row.fingerprint_hash, ()):
                shift = (
                    row.passage_offset_seconds
                    + (row.position - query_position) * self.frame_seconds
                    - query_start_seconds
                )
                key = (row.track_id, row.passage_id)
                bins = self._bins.get(key)
                if bins is None:
                    bins = self._bins[key] = {}
                    self._order = None
                shift_bin = round(shift / COHERENCE_BIN_SECONDS)
                self._changed.setdefault(key, set()).add(shift_bin)
                bins[shift_bin] = _with_lookup(bins.get(shift_bin), row.fingerprint_hash, bit)

    def release(self) -> None:
        """
        Drop everything, one play or hash at a time (call in a worker thread).

        Freeing the evidence of a long unknown passage in one go took 160-195 ms on the HA Blue,
        on the event loop when the passage closed (2026-12-05: the A3 boundary, 462 s unknown):
        harmless in a gap, audible after a soft boundary. One dict or set freed as a whole is
        one C call that keeps the GIL; popping items lets the event loop in between.
        """
        with self._lock:
            self._order = None
            for plays in (self._bins, self._counted, self._play_best, self._changed):
                while plays:
                    plays.popitem()
            for hashes in (self._dense_only, self._ordinary_seen):
                while hashes:
                    hashes.pop()

    def _forget_counts(self) -> None:
        self._counted.clear()
        self._play_best.clear()

    def best(
        self, track_id: int | None = None, min_ordinary: int = 0, large: int | None = None
    ) -> Coherence | None:
        """Return the strongest cluster (of one track if given), or None (see _best)."""
        with self._lock, self._timed("evidence best"):
            return self._best(track_id, min_ordinary, large)

    def _best(
        self, track_id: int | None = None, min_ordinary: int = 0, large: int | None = None
    ) -> Coherence | None:
        """
        Return the strongest cluster (of one track if given), or None.

        With min_ordinary, a cluster needs that many ordinary votes, unless it has at least
        large votes in total.
        """
        if self._order is None:
            self._order = sorted(self._bins)
        found: tuple[tuple[int, str], int, tuple[int, int, int, int, int]] | None = None
        for key in self._order:
            if track_id is not None and key[0] != track_id:
                continue
            counted = self._count(key[0], key[1], self._bins[key])
            choices = self._play_best.setdefault(key, {})
            if (min_ordinary, large) not in choices:
                choices[min_ordinary, large] = _strongest_center(counted, min_ordinary, large)
            center = choices[min_ordinary, large]
            if center is None:
                continue
            entry = counted[center]
            # the first strongest in (play, center) order wins, as when all were compared at once
            if found is None or entry[:2] > found[2][:2]:
                found = (key, center, entry)
        if found is None:
            return None
        (track, passage_id), center, (votes, lookups, latest, ordinary, counted_at) = found
        return Coherence(
            track,
            passage_id,
            votes,
            lookups,
            latest if counted_at == self.lookups else 0,
            center * COHERENCE_BIN_SECONDS,
            ordinary,
        )

    def _count(
        self, track: int, passage_id: str, bins: dict[int, Bin]
    ) -> dict[int, tuple[int, int, int, int, int]]:
        """Return the clusters of one play per center, recounting only around changed bins."""
        key = (track, passage_id)
        counted = self._counted.get(key)
        if counted is None:
            counted, centers = {}, set(bins)
        else:
            changed = self._changed.get(key, set())
            centers = {
                center
                for shift_bin in changed
                for center in range(shift_bin - COHERENCE_BINS, shift_bin + COHERENCE_BINS + 1)
                if center in bins
            }
        self._changed.pop(key, None)
        latest_bit = 1 << self.lookups
        dense_only = self._dense_only
        for center in centers:
            hashes: dict[str, int] = {}
            for index in range(center - COHERENCE_BINS, center + COHERENCE_BINS + 1):
                if (seen_bin := bins.get(index)) is not None:
                    for fp_hash, seen in _bin_pairs(seen_bin):
                        hashes[fp_hash] = hashes.get(fp_hash, 0) | seen
            union = 0
            latest = 0
            new_only = COUNT_NEW_HASHES_ONLY
            for seen in hashes.values():
                union |= seen & -seen if new_only else seen  # the lookup that found it first
                if seen & latest_bit:
                    latest += 1
            counted[center] = (
                len(hashes),
                union.bit_count(),
                latest,
                sum(1 for fp_hash in hashes if fp_hash not in dense_only),
                self.lookups,
            )
        self._counted[key] = counted
        # Keep each filter's strongest center up to date from the recounted centers alone: a
        # cluster's votes, lookups and ordinary votes only grow (bins only gain hashes and later
        # lookup bits; a hash is dense-only by its value, and a change of that recounts all), so
        # no other center can overtake. Re-sorting every play's clusters after each lookup grew
        # with the passage: ~90 ms per lookup on the HA Blue after 5 min unknown (2026-12-05).
        if centers and (choices := self._play_best.get(key)):
            for (min_ordinary, large), current in choices.items():
                choices[min_ordinary, large] = _strongest_center(
                    counted, min_ordinary, large, centers, current
                )
        return counted

    def _song_start_clusters(
        self, track_id: int, song_starts: dict[str, Any]
    ) -> list[tuple[int, int, int]]:
        """Return (votes, lookups, song start bin) per song start of a track (positioned plays)."""
        merged: dict[int, dict[tuple[str, str], int]] = {}
        for (track, passage_id), bins in self._bins.items():
            start = song_starts.get(passage_id)
            if track != track_id or isinstance(start, bool) or not isinstance(start, int | float):
                continue
            offset = round(float(start) / COHERENCE_BIN_SECONDS)
            for shift_bin, seen_bin in bins.items():
                target = merged.setdefault(offset - shift_bin, {})
                for fp_hash, seen in _bin_pairs(seen_bin):
                    target[passage_id, fp_hash] = target.get((passage_id, fp_hash), 0) | seen
        clusters: list[tuple[int, int, int]] = []
        for center in sorted(merged):
            votes: dict[tuple[str, str], int] = {}
            for index in range(center - COHERENCE_BINS, center + COHERENCE_BINS + 1):
                for key, seen in merged.get(index, {}).items():
                    votes[key] = votes.get(key, 0) | seen
            union = 0
            for seen in votes.values():
                union |= seen
            clusters.append((len(votes), union.bit_count(), center))
        return clusters

    def song_start(self, track_id: int, song_starts: dict[str, Any]) -> SongPosition | None:
        """Return the strongest song start of a track (see _song_start)."""
        with self._lock, self._timed("evidence position"):
            return self._song_start(track_id, song_starts)

    def _song_start(self, track_id: int, song_starts: dict[str, Any]) -> SongPosition | None:
        """
        Return the strongest song start of a track, from the plays with a stored song start.

        A shift maps a reference play onto this passage, so the song started at the reference
        play's song start minus the shift; plays without a stored start cannot say where the song
        is and are left out (their passage start is not the song start after a needle drop).
        """
        clusters = self._song_start_clusters(track_id, song_starts)
        if not clusters:
            return None
        votes_best, lookups, center = max(clusters)
        rival = max(
            (
                v
                for v, _, c in clusters
                if abs(c - center) * COHERENCE_BIN_SECONDS > POSITION_RIVAL_SECONDS
            ),
            default=0,
        )
        return SongPosition(center * COHERENCE_BIN_SECONDS, votes_best, lookups, rival)

    def votes_near(
        self, track_id: int, song_starts: dict[str, Any], start_seconds: float, tolerance: float
    ) -> int:
        """Return the votes of the strongest song start within tolerance of start_seconds."""
        with self._lock, self._timed("evidence position"):
            return self._votes_near(track_id, song_starts, start_seconds, tolerance)

    def _votes_near(
        self, track_id: int, song_starts: dict[str, Any], start_seconds: float, tolerance: float
    ) -> int:
        return max(
            (
                v
                for v, _, c in self._song_start_clusters(track_id, song_starts)
                if abs(c * COHERENCE_BIN_SECONDS - start_seconds) <= tolerance
            ),
            default=0,
        )

    def clear(self) -> None:
        """Drop all evidence (after an identification)."""
        with self._lock:
            self._clear()

    def _clear(self) -> None:
        self._bins.clear()
        self._dense_only.clear()
        self._ordinary_seen.clear()
        self._counted.clear()
        self._changed.clear()
        self._play_best.clear()
        self._order = None


@dataclass(frozen=True)
class Continuation:
    """How a part after a quiet moment relates to the play before it (the same play)."""

    agrees: bool  # its song start is the play's (within CONTINUATION_TOLERANCE_SECONDS)
    as_doubted: bool  # or the one a distrusted timecode gave the play before the gap
    play_exact: bool  # the play's song start was exact (else only assumed)

    @property
    def trusted(self) -> bool:
        """Return whether its song start agrees with what the play already says."""
        return self.agrees or self.as_doubted


@dataclass(frozen=True)
class ClosedPlay:
    """An identified passage that ended at a soft boundary (no gap): corrected later."""

    passage_id: str
    track_id: int
    song_start_at: float | None
    song_start_exact: bool
    closed_at: float  # passage seconds at the soft boundary


@dataclass(frozen=True)
class _AwaitingNeighbour:
    """A closed predicted passage with its windows, learned if the next track confirms it."""

    passage: Passage
    track: CollectionTrack
    kept: tuple[list[tuple[float, Fingerprints]], dict[float, int]]
    song_end: float
    threshold: float


@dataclass(frozen=True)
class _RecentPlay:
    """A passage closed by a real gap, kept to be confirmed by the tracks after it."""

    passage: Passage
    kept: tuple[list[tuple[float, Fingerprints]], dict[float, int]] | None  # unidentified only
    song_end: float
    threshold: float


def _same_record_track(a: CollectionTrack, b: CollectionTrack) -> bool:
    return a.release_id == b.release_id and a.track_index == b.track_index


class _ServiceNamed(logging.LoggerAdapter):  # type: ignore[type-arg]
    """
    Name the recognition service in log messages.

    "AudD" in a message becomes the engine's service_name ("Shazam", "Shazam + AudD"). The
    messages were written when AudD was the only service; the speed-calibration ones only run
    with AudD alone, so they stay right.
    """

    def __init__(self, logger: logging.Logger, engine: RecognitionEngine) -> None:
        """Log through logger, naming engine.service_name."""
        super().__init__(logger, {})
        self._engine = engine

    def process(self, msg: Any, kwargs: Any) -> tuple[Any, Any]:
        """Put the service's name in the message."""
        name = self._engine.service_name
        if isinstance(msg, str) and name != "AudD":
            msg = msg.replace("AudD", name)
        return msg, kwargs


@dataclass(eq=False)
class Passage:
    """Active state of one continuous piece of music. Discarded at the next gap."""

    window_bytes: int
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    pcm: bytearray = field(default_factory=bytearray)
    seconds: float = 0.0  # fresh audio received in this passage
    track_id: int | None = None
    metadata: dict[str, Any] | None = None
    confirmer: MatchConfirmer = field(default_factory=MatchConfirmer)
    next_local_at: float = float(SAMPLE_SECONDS)
    next_learn_at: float = 0.0
    learning_capped: bool = False
    audd_attempts: int = 0
    audd_postponed: int = 0
    next_audd_at: float = float(AUDD_FIRST_ATTEMPT_SECONDS)
    early_windows: list[tuple[float, Fingerprints]] = field(default_factory=list)
    early_holes: dict[float, int] = field(default_factory=dict)  # stream holes per window end
    evidence: TimelineEvidence = field(default_factory=TimelineEvidence)
    # passage time at which the identified song started (may be negative) and should end
    song_start_at: float | None = None
    track_end_at: float | None = None
    duration_checks_left: int = 0
    position_checks_left: int = 0  # AudD asked for the position of a local hit (see above)
    identified_at: float = 0.0  # passage seconds at identification
    uncertain_local_start: float | None = None  # the far local start that was not trusted
    song_start_exact: bool = False  # song_start_at from an AudD timecode or a stored song start
    follows: ClosedPlay | None = None  # the identified play this passage followed without a gap
    after_gap: bool = False  # opened by audio resuming after a real gap
    opens_side: bool = False  # opened by the stream starting or after a side end's silence
    opened_at: float = 0.0  # stream seconds when the passage opened
    settled: bool = False  # song start stored and the previous play corrected
    position_lookups_left: int = 0  # deciding the song start later (see LATER_POSITION_*)
    audd_hit_speed_percent: float | None = None  # correction of the sample AudD identified
    continuation_start: float | None = None  # song start if it goes on from before the gap
    title_checks_left: int = 0  # AudD's title came with an implausible timecode: ask again
    title_doubted: bool = False  # until a title check answers: windows kept, not learned
    contradicted: CollectionTrack | None = None  # the predicted track the service named otherwise
    title_checks_unanswered: int = 0
    # a distrusted AudD timecode: the song start it gave, and when to ask whether the song ended
    doubted_start: float | None = None
    # a part of an earlier play (the same song after a quiet moment): that play's passage id,
    # start (wall clock) and track; its history entry grows instead of a new one (REJOIN_*)
    continues: tuple[str, float, int] | None = None
    # the exact song start (passage time) of the play this passage continues without a gap: a
    # gap's length is measured from it, not from this part's own local position
    play_song_start_at: float | None = None
    # a track already learned under the record's name: merged into it once the passage closes
    merge_into: int | None = None
    implied_end_at: float | None = None
    end_check_at: float | None = None
    start_agreed: bool = False  # timed by two agreeing service answers (shown, not stored)
    end_check_attempts: int = 0
    length_trusted: bool = False  # the expected end comes from the record or a measured length
    length_checks: int = 0
    past_length: bool = False  # identified when already past its known length: check it
    next_heard: dict[str, Any] | None = None  # the next song, heard once by a length check
    end_evidence: TimelineEvidence | None = None  # lookups after the implied end (local check)
    audd_hole_skips: int = 0  # AudD samples skipped in a row for stream holes
    identified_locally: bool = False  # by the stored plays, not by AudD
    # (track id, plays per song-position bucket) of the other plays, read once per track
    coverage: tuple[int, dict[int, int]] | None = None
    skipped_windows: int = 0  # windows not learned: their part of the song was learned enough
    audd_last_speed: float | None = None  # speed of the latest AudD sample of this passage
    audd_last_miss: str | None = None  # reason of the latest AudD no-match of this passage
    speed_swept: bool = False  # a speed-calibration sweep ran on this passage
    calibration_requests: int = 0  # AudD requests of that sweep (not counted as attempts)
    tentative_checked: bool = False  # counted once as a track missed at the estimate
    speed_checked: bool = False  # the learned speed was checked on this (known) track
    # record context: the collection tracks this passage can be, and the predicted one (if any)
    record_tracks: tuple[CollectionTrack, ...] = ()
    prediction: CollectionTrack | None = None
    record_epoch: int = 0  # the engine's record epoch when the passage opened
    intro_seconds: float = 0.0  # quiet audio just before it opened after a gap (a quiet intro)
    # a predicted passage's sample for the recognition service, sent only if its length misfits
    verify_sample: tuple[float, bytes] | None = None
    prediction_checked: bool = False  # the service was asked once about the prediction
    prediction_checks: int = 0  # how often (no answer: ask again, Shazam is free)
    # for the play history (history.py): when it began, how it was recognized, what MA showed
    started_wall: float = 0.0
    via: str | None = None
    outcome: str | None = None
    shown: dict[str, Any] | None = None

    @property
    def short_id(self) -> str:
        """Return a log-friendly prefix of the id."""
        return self.id[:8]

    @property
    def identified(self) -> bool:
        """Return whether this passage has been identified."""
        return self.track_id is not None

    @property
    def window_ready(self) -> bool:
        """Return whether a full window of this passage's own audio is buffered."""
        return len(self.pcm) >= self.window_bytes

    def append(self, chunk: bytes, chunk_seconds: float) -> None:
        """Append audio, keeping only the newest window."""
        self.seconds += chunk_seconds
        self.pcm.extend(chunk)
        if (excess := len(self.pcm) - self.window_bytes) > 0:
            del self.pcm[:excess]


def coherent_votes_required(lookups: int) -> float:
    """Return the votes a time-consistent cluster needs after this many lookups."""
    return max(COHERENT_VOTES, COHERENT_VOTES_BASE + lookups / COHERENT_LOOKUPS_PER_EXTRA_VOTE)


def _local_song_start(
    metadata: dict[str, Any], coherence: Coherence | None
) -> tuple[float | None, bool]:
    """
    Return (song start in this passage, exact?) for a local match.

    The time shift maps the reference play onto this passage; where the song started in that
    play is stored for plays learned with an exact start. Without it the reference play is
    assumed to have started with the song (true after a silence gap).
    """
    if coherence is None:
        return None, False
    starts = metadata.get(SONG_STARTS) or {}
    reference_start = starts.get(coherence.reference_passage_id)
    if isinstance(reference_start, int | float) and not isinstance(reference_start, bool):
        return float(reference_start) - coherence.shift_seconds, True
    return -coherence.shift_seconds, False


def _song_length(metadata: dict[str, Any], hit: dict[str, Any] | None = None) -> TrackLength | None:
    """
    Return the length to use for a track, with its source; None when none is known.

    The one place that chooses between stored lengths: one measured on this turntable beats the
    service's answer at hand (hit), which beats the stored service or catalogue length. A
    record's own length comes from the collection (_record_length) and beats them all there.
    """
    if _measured(metadata):
        value, source = metadata.get("duration_seconds"), LENGTH_OBSERVED
    else:
        value = (hit or {}).get("duration_seconds") or metadata.get("duration_seconds")
        source = LENGTH_SERVICE
    return TrackLength(float(value), source) if _positive(value) else None


def _text(value: Any) -> str | None:
    """Return a non-empty string value, else None."""
    return value if isinstance(value, str) and value else None


def _same_recording(hit: dict[str, Any], metadata: dict[str, Any]) -> bool:
    """
    Return whether a service answer names this track's recording: its key or one of its aliases.

    Stricter than _same_song: the key ignores only edition suffixes like "(Remastered)", so a
    "(Live)" answer for a studio track does not give the studio track its length or position.
    """
    return track_key(hit) in {track_key(metadata), *metadata.get(ALIASES, [])}


def _same_song(hit: dict[str, Any], metadata: dict[str, Any]) -> bool:
    """
    Return whether a service answer names this track: the one "same song?" rule of the checks.

    The same key or one of the track's aliases (names merged by hand), or the same artist with a
    similar title: the record rules' spelling tolerance (collection.similar_title, measured on 321
    tracks in 0.1.1) also covers the service's own variants, e.g. "I'm Your Man (Live)" and
    "I'm Your Man (Live in Paris, 1988)" (Live In Paris 2026-12-23: compared by key, the length
    check never heard the next song twice). Used by every check that asks whether an answer names
    the song (end check, title check, length check, the next song); taking a length, position or
    speed from an answer needs the same recording (_same_recording).
    """
    if _same_recording(hit, metadata):
        return True
    return same_artist(
        str(hit.get("artist") or ""), str(metadata.get("artist") or "")
    ) and similar_title(str(hit.get("title") or ""), str(metadata.get("title") or ""))


def _measured(metadata: dict[str, Any] | None) -> bool:
    """Return whether the track's stored length was measured on this turntable (seen twice)."""
    return (metadata or {}).get(DURATION_SOURCE) == LENGTH_OBSERVED


def _positive(value: Any) -> TypeGuard[float]:
    """Return whether value is a usable positive number (a duration)."""
    return not isinstance(value, bool) and isinstance(value, int | float) and value > 0


def describe(metadata: dict[str, Any] | None) -> str:
    """Return 'Artist - Title' for logs."""
    if not metadata:
        return "<unknown>"
    return f"{metadata.get('artist')} - {metadata.get('title')}"


class RecognitionEngine:
    """
    Gap/passage state machine plus recognition and learning for one stream.

    Dependencies are injected so the engine can be tested without Music Assistant:
    - fingerprint: async PCM window -> density-reduced hashes (CPU work offloaded)
    - db: FingerprintDatabase (called through run_blocking)
    - audd: async WAV -> metadata | None, raising RecognitionError on failure; None if no service
    - publish: report metadata to MA; False means stop recognizing this stream
    - spawn: start a background task
    """

    def __init__(  # noqa: PLR0913, PLR0915 - injected dependencies keep the engine testable
        self,
        *,
        fmt: PcmFormat,
        gap_settings: GapSettings,
        fingerprint: Callable[[bytes, int], Awaitable[Fingerprints]],
        db: FingerprintDatabase,
        audd: Callable[[bytes], Awaitable[dict[str, Any] | NoMatch | None]] | None,
        publish: Callable[[dict[str, Any]], bool],
        spawn: Callable[[Coroutine[Any, Any, None]], asyncio.Task[None]],
        logger: logging.Logger,
        run_blocking: Callable[..., Awaitable[Any]] = asyncio.to_thread,
        save_sample: Callable[[bytes, dict[str, Any]], Awaitable[None]] | None = None,
        audd_speed_percent: float = 0.0,
        postpone_audd: bool = True,
        fast_start_seconds: float = 0.0,
        frame_seconds: float = PANAKO_FRAME_SECONDS,
        lookup_phases: int = 1,
        audd_thorough: bool = False,
        service_name: str = "AudD",
        first_attempt_seconds: float = AUDD_FIRST_ATTEMPT_SECONDS,
        timed: Callable[[str], AbstractContextManager[None]] | None = None,
        speed_calibration: SpeedCalibration | None = None,
        save_calibration: Callable[[SpeedCalibration], Awaitable[None]] | None = None,
        clock: Callable[[], float] = wall_clock,
        noise_floor: NoiseFloor | None = None,
        save_noise_floor: Callable[[NoiseFloor], Awaitable[None]] | None = None,
        records: RecordSource | None = None,
        play_log: Callable[[PlayRecord | PlayUpdate], None] | None = None,
        check_predictions: bool = False,
        catalogue_length: Callable[[str], Awaitable[float | None]] | None = None,
    ) -> None:
        """
        Create the engine; the stream starts inside a passage.

        With speed_calibration the AudD speed is learned (see speed_calibration.py) and
        audd_speed_percent is ignored; without it audd_speed_percent is the fixed correction.
        With noise_floor the gap thresholds follow the learned noise floor (see noise_floor.py)
        instead of gap_settings' levels; min_gap_seconds still applies.
        """
        self.fmt = fmt
        self.gap = GapDetector(gap_settings, noise_floor)
        self.noise_floor = noise_floor
        self._save_noise_floor = save_noise_floor
        self._reported_floor = noise_floor.learned if noise_floor is not None else None
        self._quiet_start_logged = False  # the start floor for quiet music is logged once
        self._fingerprint = fingerprint
        self._db = db
        self._audd = audd
        self._catalogue_length = catalogue_length
        self._save_sample = save_sample
        self.audd_speed_percent = audd_speed_percent
        self.calibration = speed_calibration
        self._save_calibration = save_calibration
        self._clock = clock
        self.postpone_audd = postpone_audd
        self.fast_start_seconds = fast_start_seconds
        self.lookup_phases = max(1, lookup_phases)
        self.audd_thorough = audd_thorough
        self.service_name = service_name  # who answers samples, for the logs: Shazam, AudD, ...
        # passage seconds of the first sample (its window ends there; at least one full window)
        self.first_attempt_seconds = max(float(SAMPLE_SECONDS), first_attempt_seconds)
        self.soft_boundaries = 0
        # the last identified play that closed: (track id, song start in stream seconds)
        self.last_play: tuple[int, float] | None = None
        # the history entry the last identified play belongs to: (passage id, wall start, track)
        self._last_entry: tuple[str, float, int] | None = None
        # the last play's distrusted AudD song start (track id, stream seconds): a part after a
        # quiet moment that agrees with it shows that it was right (Sense's quiet intro)
        self._last_doubted: tuple[int, float] | None = None
        # the last play: (track id, stream seconds its first part opened, song start exact?);
        # a part after a quiet moment is judged against it (_continues_play)
        self._last_chain: tuple[int, float, bool] | None = None
        self.last_close_at = 0.0  # stream seconds when the last passage closed
        # a length measured at a gap, kept until the next passage shows the gap was not a quiet
        # moment inside the same song (Hard Day's 0:25 noted 22.6 and 18.8 s, 2026-11-21)
        # (track id, length, silence threshold it was measured at) of the last gap
        self.pending_length: tuple[int, float, float] | None = None
        self.dropout_seconds = 0.0
        self.shown_passage_id: str | None = None  # passage whose track MA shows
        self.background: set[asyncio.Task[None]] = set()
        self.frame_seconds = frame_seconds
        self._timed = timed
        self._publish_to_ma = publish
        self._last_report: dict[str, Any] | None = None
        self._play_log = play_log
        # ask the service once about every predicted track (a free service: Shazam)
        self.check_predictions = check_predictions
        self._spawn = spawn
        self._run_blocking = run_blocking
        self._hole_cache: tuple[bytes, tuple[int, float]] | None = None
        self.logger = _ServiceNamed(logger, self)
        self.window_bytes = fmt.bytes_per_second * SAMPLE_SECONDS
        self.stream_seconds = 0.0
        self.stopped = False
        self.task: asyncio.Task[None] | None = None
        # While a service request waits for its answer (Shazam's 429 retries: up to 80 s), lookups
        # and learning go on in a second task (0.1.2; before, the windows of that time were never
        # fingerprinted: Kurt Vile B2 2026-12-12 learned nothing between 12 and 89 s).
        self.side_task: asyncio.Task[None] | None = None
        self.service_waiting: Passage | None = None  # an unidentified passage's request in flight
        self.service_busy = False  # any request in flight: no second one meanwhile
        self._side = False  # the step _schedule starts goes to the side task
        self.last_audd_at: float | None = None  # stream clock
        self.audd_backoff_seconds = 0
        self.audd_blocked_until = 0.0
        self._warned_no_token = False
        self._records = records
        # bumped at every passage close and side end: a late prediction for an older moment is
        # discarded; the prediction prepared during the current gap waits here
        self._record_epoch = 0
        self._next_prediction: CollectionTrack | None = None
        self._record_release: int | None = None  # the record identified last (a tie breaker)
        # the record tracks the passage before the current one could be (an order tie breaker)
        self._previous_record_tracks: tuple[CollectionTrack, ...] = ()
        # a predicted passage without a length, waiting for its neighbour (see NEIGHBOUR_*)
        self._awaiting_neighbour: _AwaitingNeighbour | None = None
        self._last_track_checked: _AwaitingNeighbour | None = None  # checked at the shorter silence
        self._recent_plays: deque[_RecentPlay] = deque(maxlen=RECENT_PLAYS_LOOKED_BACK)
        self.passage: Passage | None = None
        # Start inside a passage so music already playing is recognized; an idle
        # source simply closes it after min_gap_seconds without ever fingerprinting.
        self._open_passage("stream started").opens_side = True

    # ---------------------------------------------------------------- stream input

    def feed(self, chunk: bytes) -> None:
        """Process one PCM chunk. Never blocks; heavy work runs in a task."""
        if self.stopped or not chunk:
            return
        chunk_seconds = len(chunk) / self.fmt.bytes_per_second
        self.stream_seconds += chunk_seconds
        # Classify the chunk BEFORE it is buffered: a gap must be a hard boundary.
        level = pcm_dbfs(chunk, self.fmt)
        if self.noise_floor is not None:
            self._feed_noise_floor(self.noise_floor, level, chunk_seconds)
        event = self._gap_event(level, chunk_seconds)
        if event is GapEvent.GAP:
            self._close_passage(level, chunk_seconds)
        elif event is GapEvent.RESUME:
            self._resume(level)
        elif (passage := self.passage) is not None and self._past_track_end(passage):
            self._at_track_end(passage)
        if self.passage is None:
            if (
                self.pending_length is not None
                and self.stream_seconds - self.last_close_at > PENDING_LENGTH_MAX_SILENCE_SECONDS
            ):
                self._commit_pending_length()  # a long silence: the song had ended
            if (
                self.shown_passage_id is not None
                and self.gap.in_gap
                and self.gap.silence_seconds >= WITHDRAW_AFTER_SILENCE_SECONDS
            ):
                self._withdraw_shown_track(f"{WITHDRAW_AFTER_SILENCE_SECONDS:.0f}s of silence")
            self._at_side_end()
            return  # inside a gap: no buffering, fingerprinting, matching or AudD
        self.passage.append(chunk, chunk_seconds)
        self._schedule(self.passage)

    def _resume(self, level: float) -> None:
        """Open a passage after a real gap; show the track the record predicts, if any."""
        resumed = self._open_passage(f"audio resumed at {level:.1f} dBFS")
        resumed.after_gap = True
        resumed.opens_side = (
            resumed.opened_at - self.last_close_at
            >= RECORD_SIDE_END_SILENCE_SECONDS + self.gap.settings.min_gap_seconds
        )
        resumed.intro_seconds = self.gap.intro_seconds
        if resumed.intro_seconds:
            self.logger.info(
                "Passage %s: %.0fs of quiet audio before it (a quiet intro?)",
                resumed.short_id,
                resumed.intro_seconds,
            )
        if (prediction := self._next_prediction) is not None:
            self._next_prediction = None
            self._apply_prediction(resumed, prediction)

    def _side_ended(self) -> bool:
        """Return whether the silence so far is long enough to end the side."""
        return self.gap.in_gap and self.gap.silence_seconds >= RECORD_SIDE_END_SILENCE_SECONDS

    def _at_side_end(self) -> None:
        """
        Act on a long silence: the side has ended (the one "record side" rung).

        The next side waits for a recognition (no prediction, no recent plays or record tracks
        carried over), and a predicted track still waiting for its confirmation is confirmed when
        it is the side's last track (_confirm_at_side_end).
        """
        if self._recent_plays and self.gap.in_gap and self._side_ended():
            self._recent_plays.clear()  # the next side does not confirm this one
        if self._previous_record_tracks and self.gap.in_gap and self._side_ended():
            self._previous_record_tracks = ()  # the next side does not follow this one
        if (
            (waiting := self._awaiting_neighbour) is not None
            and waiting is not self._last_track_checked
            and self.gap.in_gap
            and self.gap.silence_seconds >= RECORD_LAST_TRACK_SILENCE_SECONDS
        ):
            self._last_track_checked = waiting  # once: if it is the side's last track, confirm
            self._in_background(self._confirm_at_side_end(waiting, only_if_last=True))
        if self._awaiting_neighbour is not None and self.gap.in_gap and self._side_ended():
            waiting, self._awaiting_neighbour = self._awaiting_neighbour, None
            self._in_background(self._confirm_at_side_end(waiting))
        if self._next_prediction is not None and self.gap.in_gap and self._side_ended():
            self._record_epoch += 1
            self.logger.info(
                "RECORD CONTEXT: %.0fs of silence, the side ended: no prediction of %s %s",
                self.gap.silence_seconds,
                self._next_prediction.position,
                self._next_prediction.title,
            )
            self._next_prediction = None

    def _gap_event(self, level: float, chunk_seconds: float) -> GapEvent | None:
        """Update the gap detector, treating a short run of digital zeros as a dropout."""
        if level <= DROPOUT_DBFS and not self.gap.in_gap:
            self.dropout_seconds += chunk_seconds
            identified = self.passage is not None and self.passage.identified
            if self.dropout_seconds < (
                RECONNECT_MAX_SECONDS if identified else DROPOUT_MAX_SECONDS
            ):
                return None  # keep the passage (and its clock) running through the dropout
            # the source stopped sending audio: a real gap, counted from the first zero
            event = self.gap.update(level, self.dropout_seconds)
            self.dropout_seconds = 0.0
            return event
        if self.dropout_seconds:
            self.logger.info(
                "Stream dropout: %.1fs of digital silence ignored; passage %s continues",
                self.dropout_seconds,
                self.passage.short_id if self.passage else "-",
            )
            self.dropout_seconds = 0.0
        return self.gap.update(level, chunk_seconds)

    def close(self) -> None:
        """Stop the stream and cancel in-flight work."""
        if self.passage is not None:
            self._log_play(self.passage)
            self._merge_into_record_name(self.passage)
        self._commit_pending_length()
        self.stopped = True
        self.passage = None
        for task in (self.task, self.side_task):
            if task is not None and not task.done():
                task.cancel()

    def records_changed(self) -> None:
        """
        Look the playing passage up again: new records can be asked about (guess.py).

        The identified passage that plays now was looked up before they were known: look it up
        again, so the record's names show and the next track can be predicted at the gap.
        """
        passage = self.passage
        if (
            self._records is None
            or self.stopped
            or passage is None
            or not passage.identified
            or passage.record_tracks
            or passage.metadata is None
        ):
            return
        self._in_background(self._attach_record(passage, None))

    # ---------------------------------------------------------------- passages

    def _open_passage(self, reason: str) -> Passage:
        passage = Passage(
            window_bytes=self.window_bytes,
            evidence=TimelineEvidence(self.frame_seconds, self._timed),
            opened_at=self.stream_seconds,
            next_local_at=min(EARLY_LOOKUP_FIRST_SECONDS, float(SAMPLE_SECONDS)),
            next_audd_at=self.first_attempt_seconds,
            record_epoch=self._record_epoch,
            started_wall=self._clock(),
        )
        self.passage = passage
        self.logger.info(
            "Passage %s started (%s); first lookup after %gs of fresh audio",
            passage.short_id,
            reason,
            passage.next_local_at,
        )
        return passage

    def _release(self, passage: Passage) -> None:
        """Free a closed passage's heavy state in a worker thread, not on the event loop."""
        evidence, windows = passage.evidence, passage.early_windows
        passage.evidence = TimelineEvidence(self.frame_seconds, self._timed)
        passage.early_windows = []
        self._in_background(self._free(evidence, windows))
        if passage.end_evidence is not None:
            end_evidence, passage.end_evidence = passage.end_evidence, None
            self._in_background(self._free(end_evidence, []))

    async def _free(
        self, evidence: TimelineEvidence, windows: list[tuple[float, Fingerprints]]
    ) -> None:
        await self._run_blocking(evidence_release, evidence, windows)

    def _close_passage(self, level: float, chunk_seconds: float = 0.0) -> None:
        passage = self.passage
        self.passage = None  # in-flight tasks for it now discard their results
        if passage is None:
            return
        self._record_epoch += 1
        self._next_prediction = None
        if (waiting := self._awaiting_neighbour) is not None and waiting.passage is not passage:
            self._awaiting_neighbour = None
            self._play_outcome(waiting.passage.id, outcome=OUTCOME_NOT_CONFIRMED)
            self.logger.info(
                "RECORD CONTEXT: %s %s not confirmed: the next passage was not recognized as the "
                "track after it; nothing learned (passage %s)",
                waiting.track.position,
                waiting.track.title,
                waiting.passage.short_id,
            )
        self._record_context_at_gap(passage, level, chunk_seconds)
        self._log_play(passage)
        self._release(passage)
        self._merge_into_record_name(passage)
        self._commit_pending_length()
        self.last_close_at = self.stream_seconds
        start_from_gap = self._confirm_start_by_gap(passage, level, chunk_seconds)
        if passage.track_id is not None and passage.song_start_at is not None:
            self.last_play = (passage.track_id, passage.opened_at + passage.song_start_at)
        self._last_entry = (
            None
            if passage.track_id is None
            else passage.continues
            if passage.continues is not None and passage.continues[2] == passage.track_id
            else (passage.id, passage.started_wall, passage.track_id)
        )
        self._last_doubted = (
            (passage.track_id, passage.opened_at + passage.doubted_start)
            if passage.track_id is not None
            and passage.doubted_start is not None
            and not passage.song_start_exact
            else None
        )
        # a play of several parts keeps where its first part began (a quiet intro is before it);
        # an unidentified part in between (a quiet stretch) keeps it too, as last_play (Going Home,
        # 2026-12-16: a 14 s unidentified passage inside the song)
        chain = self._last_chain
        self._last_chain = (
            chain
            if passage.track_id is None
            else (passage.track_id, chain[1], passage.song_start_exact)
            if passage.continues is not None and chain is not None and chain[0] == passage.track_id
            else (passage.track_id, passage.opened_at, passage.song_start_exact)
        )
        self.logger.info(
            "Track boundary: %.1f dBFS for %.1fs; passage %s closed after %.0fs (%s)",
            level,
            self.gap.silence_seconds,
            passage.short_id,
            passage.seconds,
            describe(passage.metadata)
            if passage.identified
            else f"predicted {passage.prediction.position} {passage.prediction.title}"
            if passage.prediction is not None
            else "unidentified",
        )
        play_start = (
            passage.play_song_start_at
            if passage.play_song_start_at is not None
            else passage.song_start_at
            if passage.song_start_exact
            else None
        )
        if (
            passage.track_id is not None
            and play_start is not None
            and level > DROPOUT_DBFS
            and not start_from_gap
        ):
            # the chunk that confirmed the gap is not part of the passage
            song_end = passage.seconds - (self.gap.silence_seconds - chunk_seconds)
            self._commit_pending_length()
            self.pending_length = (passage.track_id, song_end - play_start, self.gap.silence_dbfs)
        elif (tail_of := self._soft_boundary_tail(passage, level)) is not None:
            # the previous track went on past its expected end and stopped here
            previous = tail_of
            assert previous.song_start_at is not None  # checked by _soft_boundary_tail
            tail_end = passage.seconds - (self.gap.silence_seconds - chunk_seconds)
            length = previous.closed_at + tail_end - previous.song_start_at
            self.logger.info(
                "Passage %s was the last %.0fs of track %d after the soft boundary: "
                "its length on this record is about %.0fs",
                passage.short_id,
                tail_end,
                previous.track_id,
                length,
            )
            self.pending_length = (previous.track_id, length, self.gap.silence_dbfs)

    def _confirm_start_by_gap(self, passage: Passage, level: float, chunk_seconds: float) -> bool:
        """
        Trust a distrusted song start after all when a real gap comes where it implied the end.

        Two kinds of distrusted start, far before a passage that began after a gap: the service's
        timecode (doubted_start; Tom Odell 2026-11-24: 97 s implied, the gap at 93 s) and a weak
        local position (uncertain_local_start; 2026-12-05: 10 of 31 fitted their gap). The
        service's is judged first. Return True when the local one was trusted: its play length
        is then not observed at this gap (as since 2026-12-05).
        """
        if passage.track_id is None or passage.song_start_exact or level <= DROPOUT_DBFS:
            return False
        song_end = passage.seconds - (self.gap.silence_seconds - chunk_seconds)
        if (
            passage.doubted_start is not None
            and passage.implied_end_at is not None
            and abs(song_end - passage.implied_end_at) <= NEEDLE_DROP_END_TOLERANCE_SECONDS
        ):
            self._trust_doubted_start(passage, song_end)
            return False
        local = passage.uncertain_local_start
        if local is None or passage.song_start_at is None or passage.track_end_at is None:
            return False
        implied_end = local + passage.track_end_at - passage.song_start_at
        if not (
            -LOCAL_START_END_EARLY_SECONDS <= song_end - implied_end <= LOCAL_START_END_LATE_SECONDS
        ):
            return False
        self.logger.info(
            "The gap at %.0fs fits the end the local position implied (%.0fs): %s started %.0fs "
            "before passage %s after all",
            song_end,
            implied_end,
            describe(passage.metadata),
            -local,
            passage.short_id,
        )
        passage.song_start_at, passage.song_start_exact = local, True
        self._in_background(self._settle(passage))
        return True

    def _trust_doubted_start(self, passage: Passage, song_end: float) -> None:
        """Trust the service's distrusted timecode: the gap came where it said (a needle drop)."""
        assert passage.doubted_start is not None  # checked by the caller
        assert passage.implied_end_at is not None  # checked by the caller
        self.logger.info(
            "The gap at %.0fs fits the end AudD's timecode implied (%.0fs): %s was a needle drop "
            "(song started %.0fs before passage %s)",
            song_end,
            passage.implied_end_at,
            describe(passage.metadata),
            -passage.doubted_start,
            passage.short_id,
        )
        passage.song_start_at, passage.song_start_exact = passage.doubted_start, True
        passage.end_check_at = None
        self._in_background(self._settle(passage))

    @staticmethod
    def _soft_boundary_tail(passage: Passage, level: float) -> ClosedPlay | None:
        """
        Return the play this passage most likely finished, or None.

        AudD's length is often another edit's: a soft boundary then cuts a track early (Magic,
        2026-11-22/23: AudD 258 s, the record ~278 s) and its last seconds become a short passage
        that nothing identifies, closed by the real gap at the end of the track. That gap gives
        the track's length on this record. Not when the tail looks like another track: a
        candidate for a different track, or longer than SOFT_TAIL_MAX_SECONDS.
        """
        previous = passage.follows
        if (
            previous is None
            or passage.identified
            or previous.song_start_at is None
            or not previous.song_start_exact
            or level <= DROPOUT_DBFS
            or passage.seconds > SOFT_TAIL_MAX_SECONDS
        ):
            return None
        other = passage.evidence.best()
        if (
            other is not None
            and other.track_id != previous.track_id
            and other.votes >= POSTPONE_MIN_VOTES
        ):
            return None
        return previous

    @staticmethod
    def _past_track_end(passage: Passage) -> bool:
        return (
            passage.track_end_at is not None
            and passage.seconds >= passage.track_end_at + TRACK_END_GUARD_SECONDS
        )

    def _at_track_end(self, passage: Passage) -> None:
        """
        Close an identified passage at its track's end (soft boundary); not a predicted one.

        A predicted passage's end comes from the record's nominal length, which can be wrong
        (2026-12-10): a soft boundary there would predict, and learn, the next track inside this
        one. It plays on instead; well past that length the prediction is dropped and the
        passage is recognized as any unknown one (AudD allowed).
        """
        if passage.prediction is None or passage.identified:
            if self._length_check_first(passage):
                return
            self._end_at_track_end(passage)
            return
        assert passage.track_end_at is not None  # checked by _past_track_end
        if passage.seconds < passage.track_end_at + RECORD_LENGTH_TOLERANCE_SECONDS:
            return
        predicted, passage.prediction = passage.prediction, None
        passage.record_tracks = ()
        passage.verify_sample = None
        passage.track_end_at = None
        passage.next_audd_at = min(passage.next_audd_at, passage.seconds)
        self.logger.info(
            "RECORD CONTEXT: predicted %s %s - %s is still playing after %.0fs, longer than on "
            "the record: prediction dropped, recognizing it (passage %s)",
            predicted.position,
            predicted.artist,
            predicted.title,
            passage.seconds,
            passage.short_id,
        )

    def _length_check_first(self, passage: Passage) -> bool:
        """
        Return True when the soft boundary waits for a check of a song past its known length.

        Only a song identified when it already played longer than its catalogue length is checked
        (_check_past_length): its length is another edit's, or its name is wrong. An ordinary soft
        boundary is not asked about (measured 2026-12-22: no gain, more calls).
        """
        if (
            not passage.past_length
            or passage.length_trusted
            or passage.track_end_at is None
            or self._audd is None
            or passage.length_checks >= LENGTH_CHECK_ATTEMPTS
            or not passage.window_ready
        ):
            return False
        if not self._slot_free(passage):
            return True  # wait for the running step; the check starts on a later chunk
        passage.next_audd_at = 0.0  # a check, not an identification: not the passage's cadence
        if self._audd_wait_reason(passage) is not None:
            return True  # busy, spacing or backoff: try again on a later chunk
        passage.length_checks += 1
        passage.track_end_at += LENGTH_CHECK_AGAIN_SECONDS
        self._start(self._check_length_end(passage, bytes(passage.pcm), passage.seconds))
        return True

    async def _check_length_end(  # noqa: PLR0911 - one return per outcome
        self, passage: Passage, pcm: bytes, window_end: float
    ) -> None:
        """Ask the service whether the song past its known length has ended."""
        old_id, old_metadata = passage.track_id, passage.metadata
        if old_id is None or old_metadata is None:
            return
        self.logger.info(
            "Asking %s whether %s has ended: it plays past its known length (passage %s, check %d)",
            self.service_name,
            describe(old_metadata),
            passage.short_id,
            passage.length_checks,
        )
        hit = await self._try_audd(passage, pcm, window_end, holes_checked=True)
        if not self._is_current(passage) or passage.track_id != old_id:
            return
        if hit is None:
            self.logger.info(
                "No answer about %s: still checking (passage %s)",
                describe(old_metadata),
                passage.short_id,
            )
            return
        if _same_song(hit, old_metadata):
            passage.next_heard = None
            timecode = hit_timecode(hit)
            start = passage.song_start_at
            end = passage.track_end_at
            known_end = (end or 0.0) - LENGTH_CHECK_AGAIN_SECONDS
            if (
                timecode is not None
                and start is not None
                and end is not None
                and start + timecode * self._passage_factor(passage) <= known_end + 3
            ):
                # the sample still held this song's own last seconds (a gapless crossfade)
                passage.track_end_at = (
                    passage.seconds + LENGTH_CHECK_TAIL_SECONDS - TRACK_END_GUARD_SECONDS
                )
                self.logger.info(
                    "%s heard at %.0fs, within its length: its tail; asking again in %.0fs "
                    "(passage %s)",
                    describe(old_metadata),
                    timecode,
                    LENGTH_CHECK_TAIL_SECONDS,
                    passage.short_id,
                )
                return
            self.logger.info(
                "%s still plays: its catalogue length was another edit's; no boundary there "
                "(passage %s)",
                describe(old_metadata),
                passage.short_id,
            )
            # the service confirmed the song: a longer edit; no end guard and no more checks (AudD
            # is spared: asking every 30 s cost Sheet Music 2026-12-05 three calls)
            passage.length_checks = LENGTH_CHECK_ATTEMPTS
            passage.track_end_at = None
            passage.learning_capped = False  # learn the rest of the longer edit
            return
        timecode = hit_timecode(hit)
        new_start = (
            None if timecode is None else window_end - timecode * self._passage_factor(passage)
        )
        if new_start is None or not 0 < new_start < window_end:
            new_start = window_end - SAMPLE_SECONDS
        if passage.next_heard is None or not _same_song(hit, passage.next_heard):
            # one answer is not enough for a boundary without a gap (applause on a live record
            # sounds like another track: Live In Paris 2026-12-22): the same song twice, under
            # any of its names (Shazam alternates "I'm Your Man (Live)" and "... (Live in Paris,
            # 1988)": Live In Paris 2026-12-23, compared exactly the check never ended)
            passage.next_heard = hit
            passage.track_end_at = (
                passage.seconds + LENGTH_CHECK_TAIL_SECONDS - TRACK_END_GUARD_SECONDS
            )
            self.logger.info(
                "%s names %s once: asking again in %.0fs before ending %s (passage %s)",
                self.service_name,
                describe(hit),
                LENGTH_CHECK_TAIL_SECONDS,
                describe(old_metadata),
                passage.short_id,
            )
            return
        new_id = await self._run_blocking(self._db.upsert_track, hit)
        metadata = await self._run_blocking(self._db.track_metadata, new_id) or hit
        if not self._is_current(passage) or passage.track_id != old_id or new_id == old_id:
            return
        self.logger.info(
            "%s names %s from %.0fs: %s ended there (passage %s)",
            self.service_name,
            describe(metadata),
            new_start,
            describe(old_metadata),
            passage.short_id,
        )
        passage.track_end_at = new_start
        await self._open_next_song(
            passage,
            new_id,
            metadata,
            new_start,
            via=f"{self.service_name} (length check)",
            duration=_song_length(metadata, hit),
            exact=timecode is not None,
        )

    def _end_at_track_end(self, passage: Passage) -> None:
        """Soft boundary: the track should have ended, but no gap came (a gapless record)."""
        self.passage = None  # in-flight tasks for it now discard their results
        # in the play history too (until 0.2 a play closed here was missing: Grow Old With Me
        # into Hold Me, 2026-12-17)
        self._log_play(passage)
        self._release(passage)
        self._merge_into_record_name(passage)
        # no gap: nothing after it continues a play across a quiet moment, but the same song
        # going on past a length that was too short does (_join_after_soft_boundary)
        self._last_entry = (
            None
            if passage.track_id is None
            else passage.continues
            if passage.continues is not None and passage.continues[2] == passage.track_id
            else (passage.id, passage.started_wall, passage.track_id)
        )
        self._last_doubted = None
        self._last_chain = None
        self.logger.info(
            "Track boundary (no gap): %s should have ended at %.0fs; passage %s closed after %.0fs",
            describe(passage.metadata),
            passage.track_end_at,
            passage.short_id,
            passage.seconds,
        )
        self.soft_boundaries += 1
        self._record_epoch += 1
        self._recent_plays.clear()  # no real gap: not looked back across
        self._next_prediction = None
        following = self._open_passage("no gap after the expected end of the previous track")
        if self._records is not None and (passage.prediction or passage.record_tracks):
            # the previous track ran its length: what follows it on the record comes next
            tracks = (passage.prediction,) if passage.prediction else passage.record_tracks
            self._in_background(
                self._prepare_prediction(tracks, None, self._record_epoch, passage.short_id)
            )
        if passage.track_id is not None:
            following.follows = ClosedPlay(
                passage.id,
                passage.track_id,
                passage.song_start_at,
                passage.song_start_exact,
                passage.seconds,
            )

    def _is_current(self, passage: Passage) -> bool:
        return not self.stopped and self.passage is passage

    # ---------------------------------------------------------------- scheduling

    def _schedule(self, passage: Passage) -> None:  # noqa: PLR0911 - one return per case
        if not self._slot_free(passage):
            return
        if not passage.window_ready:
            if not passage.identified and passage.seconds >= passage.next_local_at:
                passage.next_local_at = min(
                    passage.seconds + EARLY_LOOKUP_INTERVAL_SECONDS, float(SAMPLE_SECONDS)
                )
                self._start(self._recognize(passage, bytes(passage.pcm), passage.seconds))
            return
        if passage.identified:
            if passage.learning_capped and self._end_check_due(passage, passage.seconds):
                # learning stopped before the (distrusted) end, but the check is still due
                self._start(self._check_end_safely(passage, bytes(passage.pcm), passage.seconds))
                return
            if passage.seconds < passage.next_learn_at or passage.learning_capped:
                return
            if (
                passage.track_end_at is not None
                and passage.seconds > passage.track_end_at - self._learn_guard(passage)
            ):
                passage.learning_capped = True
                self.logger.info(
                    "Passage %s: stopped learning %ds before the expected end of %s (%.0fs)",
                    passage.short_id,
                    self._learn_guard(passage),
                    describe(passage.metadata),
                    passage.track_end_at,
                )
                return
            limit = self._learn_limit(passage)
            if passage.seconds > limit:
                passage.learning_capped = True
                self.logger.info("Passage %s: stopped learning after %ds", passage.short_id, limit)
                return
            passage.next_learn_at = passage.seconds + LEARN_INTERVAL_SECONDS
            self._start(self._learn(passage, bytes(passage.pcm), passage.seconds))
            return
        if passage.seconds >= passage.next_local_at:
            passage.next_local_at = passage.seconds + LOCAL_INTERVAL_SECONDS
            self._start(self._recognize(passage, bytes(passage.pcm), passage.seconds))

    def _slot_free(self, passage: Passage) -> bool:
        """Return whether a step may start now; set whether it goes to the side task."""
        self._side = False
        if self.task is None or self.task.done():
            return True
        if self.service_waiting is not passage or (
            self.side_task is not None and not self.side_task.done()
        ):
            return False
        self._side = True  # the service keeps the task waiting: look up and learn beside it
        return True

    def _start(self, coro: Coroutine[Any, Any, None]) -> None:
        """Run a scheduled step: in the main task, or beside a request that waits (_schedule)."""
        if self._side:
            self.side_task = self._spawn(coro)
        else:
            self.task = self._spawn(coro)

    # ---------------------------------------------------------------- recognition

    async def _recognize(  # noqa: C901 - one recognition step, guarded after each await
        self, passage: Passage, pcm: bytes, window_end: float
    ) -> None:
        try:
            query = await self._fingerprint(pcm, self._divisor(window_end))
            if not self._is_current(passage):
                return
            full = len(pcm) >= self.window_bytes  # an early lookup has less audio
            window_start = window_end - len(pcm) / self.fmt.bytes_per_second
            kept = MAX_PREDICTED_WINDOWS if passage.prediction else MAX_EARLY_WINDOWS
            self._keep_verify_sample(passage, pcm, window_end, full=full)
            if full and len(passage.early_windows) < kept:
                passage.early_windows.append((window_end, query))
                passage.early_holes[window_end] = await self._holes(pcm)
            local = await self._run_blocking(self._db.lookup, query, passage.id)
            if not self._is_current(passage):
                return
            dense = self._divisor(window_end) < DENSITY_DIVISOR
            await self._run_blocking(
                evidence_add,
                passage.evidence,
                query,
                local.rows,
                window_start,
                True,  # noqa: FBT003 - a new lookup
                dense,
            )
            if not self._is_current(passage):
                return
            local = await self._other_phases(passage, pcm, window_end, local)
            if local is None:
                return
            if await self._judge_local(passage, local):
                await self._store_early_windows(passage)
                return
            if not full:
                return  # AudD and the placeholder wait for the first full window
            if passage.prediction is not None:
                await self._check_prediction(passage, pcm, query, window_end)
            elif not await self._postpone_audd(passage):
                await self._recognize_with_audd(passage, pcm, query, window_end)
            if self._is_current(passage) and not passage.identified:
                self._clear_stale_track(passage)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception("Recognition failed (passage %s)", passage.short_id)

    async def _check_prediction(
        self, passage: Passage, pcm: bytes, query: Fingerprints, window_end: float
    ) -> None:
        """
        Ask the service once whether a predicted track plays (check_predictions, e.g. Shazam).

        A play confirmed by its length alone is learned under the record's name, and later local
        hits only show it is the same audio again: a wrong first prediction (a skipped track,
        another pressing's order) would stay (user, 2026-12-10). So with a free service every
        prediction is heard once: a hit identifies the passage as usual (another track replaces
        the prediction at once); no answer leaves the length rule at the gap. A local candidate
        still postpones the check, as for any unknown track.
        """
        if (
            not self.check_predictions
            or passage.prediction_checks >= PREDICTION_CHECKS
            or self._audd_wait_reason(passage) is not None
        ):
            self.logger.debug(
                "AudD skipped (passage %s): predicted from the record", passage.short_id
            )
            return
        if await self._postpone_audd(passage):
            return
        passage.prediction_checked = True
        passage.prediction_checks += 1
        predicted = passage.prediction
        assert predicted is not None  # checked by the caller
        self.logger.info(
            "RECORD CONTEXT: checking predicted %s %s once with AudD (passage %s)",
            predicted.position,
            predicted.title,
            passage.short_id,
        )
        await self._recognize_with_audd(passage, pcm, query, window_end)
        if self._is_current(passage) and passage.prediction is not None:
            self.logger.info(
                "RECORD CONTEXT: AudD did not name %s %s; its length decides at the gap "
                "(passage %s)",
                predicted.position,
                predicted.title,
                passage.short_id,
            )

    @staticmethod
    def _keep_verify_sample(passage: Passage, pcm: bytes, window_end: float, *, full: bool) -> None:
        """Keep a predicted passage's first full window past the intro, for a misfit length."""
        if (
            full
            and passage.prediction is not None
            and passage.verify_sample is None
            and window_end >= AUDD_FIRST_ATTEMPT_SECONDS
        ):
            passage.verify_sample = (window_end, bytes(pcm))

    async def _other_phases(
        self, passage: Passage, pcm: bytes, window_end: float, local: LocalLookup
    ) -> LocalLookup | None:
        """
        Look up the same window at other sub-frame offsets; return the strongest result.

        Panako hashes depend on where the audio falls on the 2048-sample frame grid: half a
        frame of offset keeps ~1 % of the hashes of identical audio. Two plays of a record land
        at random offsets, so a lookup is repeated with the window shifted by k/phases of a frame
        (k = 1..phases-1). All phases count as one lookup for the evidence; references are learned
        from phase 0 only. Returns None if the passage changed meanwhile.
        """
        frame_bytes = self.fmt.channels * self.fmt.sample_width
        hop_frames = self.frame_seconds * self.fmt.sample_rate
        best = local
        for k in range(1, self.lookup_phases):
            skip = round(hop_frames * k / self.lookup_phases)
            query = await self._fingerprint(pcm[skip * frame_bytes :], self._divisor(window_end))
            if not self._is_current(passage):
                return None
            found = await self._run_blocking(self._db.lookup, query, passage.id)
            if not self._is_current(passage):
                return None
            start = window_end - len(pcm) / self.fmt.bytes_per_second + skip / self.fmt.sample_rate
            dense = self._divisor(window_end) < DENSITY_DIVISOR
            await self._run_blocking(
                evidence_add,
                passage.evidence,
                query,
                found.rows,
                start,
                False,  # noqa: FBT003 - another phase of the same lookup
                dense,
            )
            if not self._is_current(passage):
                return None
            if found.best is not None and (
                best.best is None or found.best.best_votes > best.best.best_votes
            ):
                best = found
        return best

    async def _recognize_with_audd(
        self, passage: Passage, pcm: bytes, query: Fingerprints, window_end: float
    ) -> None:
        """Ask AudD (if allowed); on a hit identify the passage and learn its windows."""
        hit = await self._try_audd(passage, pcm, window_end)
        if passage.identified:
            if hit is not None:
                self.logger.info(
                    "%s answered %s after the passage was recognized locally: kept the local "
                    "recognition (passage %s)",
                    self.service_name,
                    describe(hit),
                    passage.short_id,
                )
            return
        if hit is None and self._sweep_due(passage):
            hit = await self._speed_sweep(passage, pcm, window_end)
        elif hit is not None and passage.audd_hit_speed_percent is not None:
            await self._learn_speed(passage.audd_hit_speed_percent)
        if hit is None or not self._is_current(passage):
            return
        track_id = await self._run_blocking(self._db.upsert_track, hit)
        # show what is stored: a known track keeps its first metadata (see upsert_track)
        metadata = await self._run_blocking(self._db.track_metadata, track_id) or hit
        if not self._is_current(passage):
            return
        answered_by = str(hit.get("service") or self.service_name)
        self.logger.info(
            "%s HIT: %s (passage %s, attempt %d)",
            answered_by,
            describe(metadata),
            passage.short_id,
            passage.audd_attempts,
        )
        # Timing comes from this hit: the timecode is where this sample ended in the song.
        duration = _song_length(metadata, hit)
        timecode = hit_timecode(hit)
        song_start_at, exact = self._audd_song_start(
            passage, track_id, metadata, window_end, timecode, duration=duration
        )
        if exact and timecode is not None:
            metadata = await self._ran_past_length(passage, track_id, metadata, timecode, hit)
            if not self._is_current(passage):
                return
        self._identify(
            passage,
            track_id,
            metadata,
            via=answered_by,
            song_start_at=song_start_at,
            song_start_exact=exact,
            duration=duration,
        )
        await self._settle(passage)
        # Learn every lookup window of this passage, including the one AudD identified.
        if not passage.early_windows or passage.early_windows[-1][0] != window_end:
            passage.early_windows.append((window_end, query))
            passage.early_holes[window_end] = await self._holes(pcm)
        await self._store_early_windows(passage)

    async def _ran_past_length(
        self,
        passage: Passage,
        track_id: int,
        metadata: dict[str, Any],
        timecode: float,
        hit: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Replace the stored AudD length when this hit's song position is already past it.

        Another edit's length (Barry White Sheet Music A1, 2026-12-05: 294 s stored, the LP plays
        7 min) gave every later play a false track boundary until two real ends were observed.
        Returns the track's metadata as stored now.
        """
        stored_value, longer_value = metadata.get("duration_seconds"), hit.get("duration_seconds")
        if _measured(metadata) or not _positive(stored_value) or not _positive(longer_value):
            return metadata
        stored, longer = float(stored_value), float(longer_value)  # int or float
        if timecode <= stored + SONG_START_TOLERANCE_SECONDS or longer <= timecode:
            return metadata
        if not await self._run_blocking(self._db.distrust_duration, track_id, longer):
            return metadata
        self.logger.info(
            "%s is at %.0fs of the song, past its stored length (%.0fs): stored AudD's %.0fs "
            "instead (passage %s)",
            describe(metadata),
            timecode,
            stored,
            longer,
            passage.short_id,
        )
        return await self._run_blocking(self._db.track_metadata, track_id) or metadata

    async def _judge_local(self, passage: Passage, local: LocalLookup) -> bool:
        """Apply the acceptance rules; return True if the passage got identified."""
        candidate, metadata = local.best, local.metadata
        decision = Decision.REJECT
        if candidate is None or metadata is None:
            passage.confirmer.record_miss()
            self.logger.debug("LOCAL MISS: no candidate (passage %s)", passage.short_id)
        else:
            decision = passage.confirmer.consider(candidate)
            coherence = await self._run_blocking(
                evidence_best, passage.evidence, candidate.track_id, 0, None
            )
            if (
                decision is Decision.ACCEPT_CONFIRMED
                and CONFIRM_COHERENT_VOTES > 0  # 0 switches the rule off (experiments)
            ) and (
                coherence is None
                or coherence.votes < CONFIRM_COHERENT_VOTES
                or coherence.lookups < CONFIRMATIONS_REQUIRED
            ):
                # The windows agree on the track but not on the time shift: not yet one recording.
                decision = Decision.PENDING
                passage.confirmer.pending_track_id = candidate.track_id
                passage.confirmer.pending_count = CONFIRMATIONS_REQUIRED - 1
            self.logger.info(
                "LOCAL %s: %s votes=%d moments=%s acc=%d ratio=%.3f shared=%d ref=%d offset=%+d "
                "ref_passage=%s at=%.0fs -> %s (passage %s)",
                "HIT" if decision.accepted else "CANDIDATE",
                describe(metadata),
                candidate.best_votes,
                "-" if candidate.moments is None else candidate.moments,
                coherence.votes if coherence else 0,
                candidate.ratio,
                candidate.shared_hashes,
                candidate.reference_id,
                candidate.best_offset,
                candidate.reference_passage_id[:8],
                passage.seconds,
                decision.value,
                passage.short_id,
            )
            if decision.accepted:
                start, exact = self._local_song_start(passage, metadata, coherence)
                self._identify(
                    passage,
                    candidate.track_id,
                    metadata,
                    via="local",
                    song_start_at=start,
                    song_start_exact=exact,
                    duration=_song_length(metadata),
                )
                await self._settle(passage)
                return True
        return await self._judge_timeline(passage)

    def _join_last_entry(self, passage: Passage, track_id: int | None) -> None:
        """Make this passage a part of the last play's history entry (one entry)."""
        entry = self._last_entry
        if entry is None or entry[2] != track_id:
            return
        passage.continues = entry
        self.logger.info(
            "Passage %s is part of the same play as passage %s: one history entry",
            passage.short_id,
            entry[0][:8],
        )

    def _join_after_soft_boundary(self, passage: Passage, track_id: int) -> ClosedPlay | None:
        """
        Make the same song, heard right after a soft boundary, part of that play's entry.

        Without a gap the needle stayed down: the song simply ran past a length that was too
        short (Boney M.'s Mary's Boy Child on a compilation, 2026-12-17: Shazam's 310 s, a
        repeating chorus put the local position 34 s off, and the play showed twice).
        """
        previous, entry = passage.follows, self._last_entry
        if (
            previous is None
            or previous.track_id != track_id
            or passage.continues is not None
            or entry is None
            or entry[2] != track_id
        ):
            return None
        passage.continues = entry
        self.logger.info(
            "Passage %s is part of the same play as passage %s (no gap between them): one "
            "history entry",
            passage.short_id,
            entry[0][:8],
        )
        return previous

    def _continues_play(
        self, passage: Passage, track_id: int | None, start: float | None
    ) -> Continuation | None:
        """
        Return how a part after a quiet moment relates to the play before it, or None.

        The same play: the same song after at most REJOIN_MAX_SILENCE_SECONDS of silence, its
        song start no later than the play's (not played again from the start) and at most
        QUIET_INTRO_MAX_SECONDS before its first part (a quiet intro below the silence threshold:
        Sense, 2026-12-17/20). Such a part joins the play's history entry (one entry, whether or
        not its own position is trusted: that is the caller's, see Continuation).
        """
        last, chain = self.last_play, self._last_chain
        if (
            start is None
            or last is None
            or chain is None
            or last[0] != track_id
            or chain[0] != track_id
            or not passage.after_gap
            or passage.opened_at - self.last_close_at > REJOIN_MAX_SILENCE_SECONDS
        ):
            return None
        began = passage.opened_at + start  # where this part puts the song start
        doubted = self._last_doubted
        as_doubted = (
            doubted is not None
            and doubted[0] == track_id
            and abs(began - doubted[1]) <= CONTINUATION_TOLERANCE_SECONDS
        )
        # also after an "exact" start: a service's edit without the quiet intro puts it there
        # (Sense, 2026-12-17: Shazam placed the first part 32 s late). A needle moved on within
        # the song (Foreigner Suite, 2026-11-20: 40 s on after 13 s) is then the same play too.
        earliest = min(last[1], chain[1]) - QUIET_INTRO_MAX_SECONDS
        if not as_doubted and not earliest <= began <= last[1] + CONTINUATION_TOLERANCE_SECONDS:
            return None
        self._join_last_entry(passage, track_id)
        return Continuation(
            agrees=abs(began - last[1]) <= CONTINUATION_TOLERANCE_SECONDS,
            as_doubted=as_doubted,
            play_exact=chain[2],
        )

    def _log_continues(
        self, passage: Passage, metadata: dict[str, Any], start: float, found: Continuation
    ) -> None:
        self.logger.info(
            "%s continues the play before the gap (song started %.0fs before this passage%s) "
            "(passage %s)",
            describe(metadata),
            -start,
            ", as the timecode before the gap said"
            if found.as_doubted
            else ""
            if found.agrees
            else ", so the play before the gap began in its quiet intro",
            passage.short_id,
        )

    def _continuation_start(
        self,
        passage: Passage,
        track_id: int | None,
        max_resume: float = CONTINUATION_MAX_RESUME_SECONDS,
    ) -> float | None:
        """Return the song start if this passage (after a gap) continues the same song, or None."""
        if not passage.after_gap or self.last_play is None or self.last_play[0] != track_id:
            return None
        if passage.opened_at - self.last_close_at > max_resume:
            return None  # a longer silence: the needle was lifted, not a quiet moment
        start = self.last_play[1] - passage.opened_at
        return start if start < 0 else None

    def _audd_song_start(  # noqa: PLR0913 - the length is optional and keyword-only
        self,
        passage: Passage,
        track_id: int | None,
        metadata: dict[str, Any],
        window_end: float,
        timecode: float | None,
        *,
        duration: TrackLength | None = None,
    ) -> tuple[float | None, bool]:
        """
        Return (song start, exact?) from an AudD timecode, distrusting another edit's timecode.

        AudD often matches another edit of the recording (In The Air Tonight: a 7:18 upload for
        a 5:13 single, 2026-11-20); its timecode then puts the song start minutes before a
        passage that began after a real gap, which ended the passage mid-song and, stored as
        exact, misled every later local hit. Like a weak local position (LOCAL_START_PRIOR_*):
        assume the song started with the passage, not exact; deciding the position later from
        positioned plays can still correct it. Not when the gap split this same song (a quiet
        moment, Hard Day 2026-11-19): the play before the gap then puts the song start at the
        same moment, within CONTINUATION_TOLERANCE_SECONDS.
        """
        if timecode is None:
            return None, False
        start = window_end - timecode * self._passage_factor(passage)
        if passage.after_gap and start < -LOCAL_START_PRIOR_SECONDS:
            found = self._continues_play(passage, track_id, start)
            # trusted after a play without an exact start too (Sense, 2026-12-20: Shazam placed
            # the third part right, 26 s before where the first part's assumed start put it)
            if found is not None and (found.trusted or not found.play_exact):
                self._log_continues(passage, metadata, start, found)
                return start, True
            self.logger.info(
                "AudD places %s %.0fs before this passage began, which began after a gap: "
                "probably another edit's timecode; assuming the song started with it (passage %s)",
                describe(metadata),
                -start,
                passage.short_id,
            )
            passage.title_checks_left = MAX_TITLE_CHECKS_PER_PASSAGE
            passage.title_doubted = True
            self._plan_end_check(passage, metadata, start, duration, window_end)
            return 0.0, False
        return start, True

    def _plan_end_check(
        self,
        passage: Passage,
        metadata: dict[str, Any],
        start: float,
        duration: TrackLength | None,
        window_end: float,
    ) -> None:
        """Ask AudD again just after the end its own timecode implies (a needle drop?)."""
        if duration is None:
            return
        implied_end = start + duration.seconds * self._passage_factor(passage)
        if implied_end <= window_end:
            return  # by AudD's timecode the song has ended already: it cannot be right
        passage.doubted_start = start
        passage.implied_end_at = implied_end
        passage.end_check_at = implied_end + END_CHECK_DELAY_SECONDS
        self.logger.info(
            "If it was a needle drop, %s ends at %.0fs: asking AudD again at %.0fs (passage %s)",
            describe(metadata),
            implied_end,
            passage.end_check_at,
            passage.short_id,
        )

    def _local_song_start(
        self, passage: Passage, metadata: dict[str, Any], coherence: Coherence | None
    ) -> tuple[float | None, bool]:
        """Return (song start, exact?) for a local match, distrusting weak far positions."""
        start, exact = _local_song_start(metadata, coherence)
        track_id = coherence.track_id if coherence is not None else None
        continuation = self._continuation_start(passage, track_id)
        found = self._continues_play(passage, track_id, start)
        if found is not None and (found.trusted or (exact and not found.play_exact)):
            assert start is not None  # _continues_play needs it
            self._log_continues(passage, metadata, start, found)
            # exact with evidence of its own, or by agreeing with a play whose start was exact (an
            # assumed start stays assumed: Sense, 2026-12-18 18:18)
            return start, exact or found.as_doubted or (found.agrees and found.play_exact)
        if (
            start is not None
            and coherence is not None
            and passage.after_gap
            and start < -LOCAL_START_PRIOR_SECONDS
            and coherence.votes < RELIABLE_POSITION_VOTES
        ):
            if continuation is not None:
                # the gap split this song (a quiet moment): it goes on, whatever a loop says
                passage.continuation_start = continuation
                self.logger.info(
                    "Position of %s uncertain (song start %.0fs from %d votes) in a passage that "
                    "began after a gap; it probably continues the play before the gap (song start "
                    "%.0fs): to be confirmed (passage %s)",
                    describe(metadata),
                    start,
                    coherence.votes,
                    continuation,
                    passage.short_id,
                )
                return continuation, False
            self.logger.info(
                "Position of %s uncertain (song start %.0fs from %d votes) in a passage that "
                "began after a gap: assuming the song started with it (passage %s)",
                describe(metadata),
                start,
                coherence.votes,
                passage.short_id,
            )
            passage.uncertain_local_start = start
            return 0.0, False
        return start, exact

    async def _judge_timeline(self, passage: Passage) -> bool:
        """Accept the strongest time-consistent cluster once it has enough evidence."""
        coherence = await self._run_blocking(
            evidence_best,
            passage.evidence,
            None,
            COHERENT_ORDINARY_VOTES,
            COHERENT_LARGE_VOTES,
        )
        if coherence is None or coherence.votes < coherent_votes_required(passage.evidence.lookups):
            return False
        if coherence.lookups < COHERENT_LOOKUPS and not (
            coherence.votes >= COHERENT_SINGLE_LOOKUP_VOTES
            and coherence.ordinary_votes >= COHERENT_ORDINARY_VOTES
        ):
            return False
        metadata = await self._run_blocking(self._db.track_metadata, coherence.track_id)
        if metadata is None or not self._is_current(passage):
            return False
        passage.confirmer.reset()
        self.logger.info(
            "LOCAL HIT: %s votes=%d acc=%d ratio=1.000 lookups=%d shift=%+.2fs "
            "ref_passage=%s at=%.0fs -> %s (passage %s)",
            describe(metadata),
            coherence.latest_votes,
            coherence.votes,
            coherence.lookups,
            coherence.shift_seconds,
            coherence.reference_passage_id[:8],
            passage.seconds,
            Decision.ACCEPT_COHERENT.value,
            passage.short_id,
        )
        start, exact = self._local_song_start(passage, metadata, coherence)
        self._identify(
            passage,
            coherence.track_id,
            metadata,
            via="local",
            song_start_at=start,
            song_start_exact=exact,
            duration=_song_length(metadata),
        )
        await self._settle(passage)
        return True

    def _divisor(self, window_end: float) -> int:
        """Fingerprint density for a window: denser at the start of a passage when enabled."""
        if self.fast_start_seconds and window_end <= self.fast_start_seconds:
            return FAST_START_DENSITY_DIVISOR
        return DENSITY_DIVISOR

    async def _postpone_audd(self, passage: Passage) -> bool:
        """Return True (and log) when AudD is due but a local candidate looks promising."""
        if not self.postpone_audd or self._audd is None:
            return False
        if passage.audd_postponed >= MAX_AUDD_POSTPONES:
            return False
        latest = passage.confirmer.latest
        track_id = latest[0] if latest and latest[1] >= POSTPONE_MIN_VOTES else None
        coherence = await self._run_blocking(evidence_best, passage.evidence, track_id, 0, None)
        if track_id is None:
            # or a cluster that would be accepted but for its ordinary votes (a genuine one mostly
            # gets them a lookup later: regression 2026-11-22, 5 of 170 local hits went to AudD)
            if (
                coherence is None
                or coherence.votes < coherent_votes_required(passage.evidence.lookups)
                or coherence.lookups < COHERENT_LOOKUPS
            ):
                return False  # no promising candidate
            track_id = coherence.track_id
        if self._audd_wait_reason(passage) is not None:
            return False  # AudD isn't due anyway
        passage.audd_postponed += 1
        self.logger.info(
            "AudD postponed (%d/%d): local candidate track %d has %d votes so far (passage %s)",
            passage.audd_postponed,
            MAX_AUDD_POSTPONES,
            track_id,
            coherence.votes if coherence else (latest[1] if latest else 0),
            passage.short_id,
        )
        return True

    def _audd_wait_reason(self, passage: Passage) -> str | None:
        """Return why AudD may not be called now, or None if it may."""
        if self.service_busy:
            return "a request is still waiting for its answer"
        if passage.audd_attempts >= self._audd_max_attempts:
            return f"attempt limit ({self._audd_max_attempts}) reached for this passage"
        if passage.seconds < passage.next_audd_at:
            return f"next passage attempt at {passage.next_audd_at:.0f}s"
        if self.stream_seconds < self.audd_blocked_until:
            return f"error backoff ({self.audd_backoff_seconds}s)"
        if (
            self.last_audd_at is not None
            and self.stream_seconds - self.last_audd_at < AUDD_MIN_INTERVAL_SECONDS
        ):
            return "stream-wide minimum interval"
        return None

    async def _try_audd(  # noqa: PLR0911 - every refusal and outcome returns early
        self,
        passage: Passage,
        pcm: bytes,
        window_end: float,
        speed: float | None = None,
        *,
        holes_checked: bool = False,
    ) -> dict[str, Any] | None:
        if self._audd is None:
            if not self._warned_no_token:
                self._warned_no_token = True
                self.logger.warning(
                    "No recognition service (Shazam off, no AudD API token): unknown tracks "
                    "cannot be identified or learned; only previously learned tracks are "
                    "recognized"
                )
            return None
        if (reason := self._audd_wait_reason(passage)) is not None:
            self.logger.debug("AudD skipped (passage %s): %s", passage.short_id, reason)
            return None
        if not holes_checked and await self._wait_for_clean_sample(passage, pcm):
            return None
        passage.audd_attempts += 1
        fast = self.audd_thorough or passage.audd_attempts < AUDD_FAST_ATTEMPTS
        passage.next_audd_at = passage.seconds + (
            AUDD_FAST_INTERVAL_SECONDS if fast else AUDD_SLOW_INTERVAL_SECONDS
        )
        self.last_audd_at = self.stream_seconds
        if speed is None:
            speed = self._attempt_speed(passage.audd_attempts)
        passage.audd_last_speed = speed
        passage.audd_last_miss = None
        self.logger.info(
            "%s attempt %d/%d on %ds sample at %+.1f%% (passage %s)",
            self.service_name,
            passage.audd_attempts,
            self._audd_max_attempts,
            SAMPLE_SECONDS,
            speed,
            passage.short_id,
        )
        # off the event loop: resampling 12 s for the speed correction is real CPU work
        wav = await self._run_blocking(pcm_to_wav, pcm, self.fmt, speed)
        try:
            result = await self._ask_service(passage, wav)
        except asyncio.CancelledError:
            raise
        except RecognitionError as err:
            self._register_audd_failure(str(err))
            await self._keep_sample(wav, pcm, passage, window_end, f"error: {err}", speed=speed)
            return None
        except Exception as err:  # noqa: BLE001 - any failure is an AudD failure, never fatal
            self._register_audd_failure(f"{type(err).__name__}: {err}")
            await self._keep_sample(
                wav, pcm, passage, window_end, f"error: {type(err).__name__}", speed=speed
            )
            return None
        self.audd_backoff_seconds = 0
        self.audd_blocked_until = 0.0
        if result is None or isinstance(result, NoMatch):
            reason = result.reason if isinstance(result, NoMatch) else "no result"
            self.logger.info(
                "%s: no match: %s (passage %s); retrying later",
                self.service_name,
                reason,
                passage.short_id,
            )
            passage.audd_last_miss = reason
            await self._keep_sample(
                wav, pcm, passage, window_end, f"no match: {reason}", speed=speed
            )
            await self._note_tentative_miss(passage)
            return None
        await self._keep_sample(
            wav, pcm, passage, window_end, f"hit: {describe(result)}", speed=speed
        )
        passage.audd_hit_speed_percent = speed
        return result

    async def _ask_service(self, passage: Passage, wav: bytes) -> dict[str, Any] | NoMatch | None:
        """Send one request; while it waits, an unknown passage goes on being looked up."""
        assert self._audd is not None  # checked by the caller
        self.service_busy = True
        if not passage.identified:
            self.service_waiting = passage
        try:
            return await self._audd(wav)
        finally:
            self.service_busy = False
            self.service_waiting = None

    async def _wait_for_clean_sample(self, passage: Passage, pcm: bytes) -> bool:
        """
        Return True if this AudD sample has many stream holes and a cleaner window should be awaited.

        Call only when AudD would be asked now. Waits at most AUDD_MAX_HOLE_SKIPS windows in a
        row; after that the sample goes anyway.
        """
        holes, longest = await self._hole_stats(pcm)
        if holes >= AUDD_HOLES_TO_WAIT and passage.audd_hole_skips < AUDD_MAX_HOLE_SKIPS:
            passage.audd_hole_skips += 1
            self.logger.info(
                "AudD sample has %d stream hole(s) (longest %d ms): waiting for a clean window "
                "(%d/%d, passage %s)",
                holes,
                round(longest * 1000),
                passage.audd_hole_skips,
                AUDD_MAX_HOLE_SKIPS,
                passage.short_id,
            )
            return True
        if holes >= AUDD_HOLES_TO_WAIT:
            self.logger.info(
                "AudD sample has %d stream hole(s) (longest %d ms): no cleaner window, "
                "sending it anyway (passage %s)",
                holes,
                round(longest * 1000),
                passage.short_id,
            )
        passage.audd_hole_skips = 0
        return False

    def _attempt_speed(self, attempt: int) -> float:
        """Return the speed correction (%) for the n-th AudD attempt of a passage (1-based)."""
        if self.calibration is not None:
            return self.calibration.attempt_speed(attempt)
        offset = AUDD_SPEED_PATTERN[(attempt - 1) % len(AUDD_SPEED_PATTERN)]
        return self.audd_speed_percent + offset * AUDD_SPEED_STEP_PERCENT

    # ------------------------------------------------------------ speed calibration

    def _sweep_due(self, passage: Passage) -> bool:
        """Return whether this AudD miss should start a speed-calibration sweep."""
        cal = self.calibration
        return (
            cal is not None
            and not passage.speed_swept
            and passage.audd_last_miss == "no result"  # not error 300 (near-silence), not an error
            and self._is_current(passage)
            and cal.sweep_allowed(self._clock())
        )

    async def _speed_sweep(
        self,
        passage: Passage,
        pcm: bytes,
        window_end: float,
        *,
        expect: set[str] | None = None,
        first: float | None = None,
    ) -> dict[str, Any] | None:
        """
        Send the sample that just missed at other speeds; on a hit, measure AudD's window.

        Returns AudD's result (the passage is identified by it) or None. Stops without a verdict
        when the passage ends or AudD fails (the next unknown track sweeps again). With expect
        (checking a known track) only those song keys count as a hit.
        """
        cal = self.calibration
        assert cal is not None
        passage.speed_swept = True
        tried = {passage.audd_last_speed}
        speeds = [s for s in cal.sweep_speeds() if s not in tried]
        if first is not None:
            speeds = [first, *(s for s in speeds if s != first)]
            self.logger.info(
                "Speed calibration: trying a sample at up to %d speeds (%+.1f%% .. %+.1f%%) "
                "(passage %s)",
                len(speeds),
                min(speeds),
                max(speeds),
                passage.short_id,
            )
        else:
            self.logger.info(
                "Speed calibration: AudD missed at %+.2f%%; trying the same sample at up to %d "
                "other speeds (%+.1f%% .. %+.1f%%) (passage %s)",
                passage.audd_last_speed or 0.0,
                len(speeds),
                min(speeds),
                max(speeds),
                passage.short_id,
            )
        found: tuple[float, dict[str, Any]] | None = None
        for speed in speeds:
            outcome = await self._sweep_request(passage, pcm, window_end, speed)
            if outcome is False:
                return None  # passage ended or AudD failed: no verdict
            if isinstance(outcome, dict) and (expect is None or track_key(outcome) in expect):
                found = (speed, outcome)
                break
        if found is None:
            cal.record_dry_sweep(self._clock())
            self.logger.info(
                "Speed calibration: no song at any speed (an unknown record, or a turntable far "
                "off speed); dry sweep %d/%d (passage %s)",
                cal.dry_sweeps,
                calibration_rules.MAX_DRY_SWEEPS,
                passage.short_id,
            )
            await self._store_calibration()
            return None
        speed, hit = found
        low, high = await self._measure_window(passage, pcm, window_end, speed, track_key(hit))
        was = cal.estimate
        cal.record_window(low, high)
        cal.check_due = False
        cal.suspect_tracks = 0
        self.logger.info(
            "Speed calibration: AudD named %s from %+.2f%% to %+.2f%%: estimate %+.2f%% (was "
            "%+.2f%%; %s) (passage %s)",
            describe(hit),
            low,
            high,
            cal.estimate,
            was,
            "confirmed by its neighbours"
            if cal.calibrated
            else "one speed only: tentative until the next identification",
            passage.short_id,
        )
        await self._store_calibration()
        if not self._is_current(passage):
            return None
        passage.audd_hit_speed_percent = round((low + high) / 2, 3)
        return hit

    async def _measure_window(
        self, passage: Passage, pcm: bytes, window_end: float, speed: float, song: str
    ) -> tuple[float, float]:
        """Return the speeds around a sweep hit at which AudD names the same song."""
        low = high = speed
        for direction in (-1, 1):
            for edge in edge_speeds(speed, direction):
                outcome = await self._sweep_request(passage, pcm, window_end, edge)
                if outcome is False:
                    return low, high  # keep what was found: at worst a tentative estimate
                if not isinstance(outcome, dict) or track_key(outcome) != song:
                    break
                low, high = min(low, edge), max(high, edge)
        return low, high

    async def _sweep_request(
        self, passage: Passage, pcm: bytes, window_end: float, speed: float
    ) -> dict[str, Any] | bool:
        """One sweep request: AudD's result, True for a no-match, False to stop the sweep."""
        await asyncio.sleep(calibration_rules.SWEEP_INTERVAL_SECONDS)
        if self.stopped or not self._is_current(passage) or self._audd is None:
            return False
        wav = await self._run_blocking(pcm_to_wav, pcm, self.fmt, speed)
        self.last_audd_at = self.stream_seconds
        passage.calibration_requests += 1
        try:
            result = await self._ask_service(passage, wav)
        except asyncio.CancelledError:
            raise
        except Exception as err:  # noqa: BLE001 - an AudD failure ends the sweep, never fatal
            self._register_audd_failure(f"{type(err).__name__}: {err}")
            return False
        if result is None or isinstance(result, NoMatch):
            self.logger.debug("Speed calibration: no match at %+.2f%%", speed)
            await self._keep_sample(wav, pcm, passage, window_end, "sweep: no match", speed=speed)
            return True
        self.logger.info(
            "Speed calibration: %s at %+.2f%% (passage %s)",
            describe(result),
            speed,
            passage.short_id,
        )
        await self._keep_sample(
            wav, pcm, passage, window_end, f"sweep hit: {describe(result)}", speed=speed
        )
        return result

    async def _learn_speed(self, speed: float) -> None:
        """Confirm or refine the estimate after an AudD identification at this speed."""
        cal = self.calibration
        if cal is None or cal.state == calibration_rules.UNCALIBRATED:
            return
        was = cal.estimate
        confirmed = cal.state == calibration_rules.TENTATIVE
        cal.record_hit(speed)
        self.logger.info(
            "Speed calibration: AudD hit at %+.2f%%: estimate %+.2f%% -> %+.2f%%%s",
            speed,
            was,
            cal.estimate,
            " (tentative estimate confirmed)" if confirmed else "",
        )
        await self._store_calibration()

    async def _note_tentative_miss(self, passage: Passage) -> None:
        """Count an unknown track AudD keeps missing at the estimate (see record_missed_track)."""
        cal = self.calibration
        if (
            cal is None
            or passage.identified
            or passage.tentative_checked
            or passage.audd_attempts < calibration_rules.TENTATIVE_MISSED_ATTEMPTS
        ):
            return
        passage.tentative_checked = True
        change = cal.record_missed_track()
        if change == "dropped":
            self.logger.info(
                "Speed calibration: the tentative estimate found nothing on %d tracks; "
                "calibrating again (passage %s)",
                calibration_rules.TENTATIVE_MISSED_TRACKS,
                passage.short_id,
            )
        elif change == "suspect":
            self.logger.info(
                "Speed calibration: AudD identified none of the last %d tracks at %+.2f%%: an "
                "unknown record, or the speed changed; checking on the next track recognized "
                "locally (passage %s)",
                calibration_rules.SUSPECT_TRACKS,
                cal.estimate,
                passage.short_id,
            )
        await self._store_calibration()

    def _speed_check_due(self, passage: Passage, window_end: float) -> bool:
        """Return whether to check the learned speed on this locally recognized track now."""
        cal = self.calibration
        return (
            cal is not None
            and cal.state != calibration_rules.TENTATIVE  # uncalibrated: forgotten (forget())
            and cal.check_due
            and passage.identified_locally
            and not passage.speed_checked
            and passage.metadata is not None
            and window_end >= AUDD_FIRST_ATTEMPT_SECONDS  # past most intros
            and passage.seconds >= passage.identified_at + SAMPLE_SECONDS
            and self._is_current(passage)
            and self._audd_wait_reason(passage) is None
        )

    async def _check_speed(self, passage: Passage, pcm: bytes, window_end: float) -> None:
        """Send a track AudD knows once at the estimate; on a miss, sweep for that song."""
        cal = self.calibration
        assert cal is not None
        assert passage.metadata is not None
        passage.speed_checked = True
        known = {track_key(passage.metadata), *passage.metadata.get(ALIASES, [])}
        if not cal.calibrated:
            await self._learn_speed_on_known(passage, pcm, window_end, known)
            return
        self.logger.info(
            "Speed calibration: checking %+.2f%% on %s, a track AudD knows (passage %s)",
            cal.estimate,
            describe(passage.metadata),
            passage.short_id,
        )
        hit = await self._try_audd(passage, pcm, window_end, speed=cal.estimate)
        if hit is not None:
            if track_key(hit) in known:
                cal.record_hit(cal.estimate)
                self.logger.info(
                    "Speed calibration: AudD still names it at %+.2f%%: the speed is fine, the "
                    "tracks AudD missed were unknown to it (passage %s)",
                    cal.estimate,
                    passage.short_id,
                )
            else:
                self.logger.info(
                    "Speed calibration: AudD named %s instead: no verdict, checking on the next "
                    "known track (passage %s)",
                    describe(hit),
                    passage.short_id,
                )
            await self._store_calibration()
            return
        if passage.audd_last_miss != "no result" or not cal.check_sweep_allowed(self._clock()):
            return  # no verdict now: the check stays due for the next known track
        found = await self._speed_sweep(passage, pcm, window_end, expect=known)
        if found is None and self._is_current(passage):
            self.logger.info(
                "Speed calibration: %s not found at any speed (AudD may not know this part of "
                "it): keeping %+.2f%% (passage %s)",
                describe(passage.metadata),
                cal.estimate,
                passage.short_id,
            )

    async def _learn_speed_on_known(
        self, passage: Passage, pcm: bytes, window_end: float, known: set[str]
    ) -> None:
        """
        Learn a forgotten speed on a track AudD knows: sweep at once, only that song counts.

        After 'Forget the learned speed' there is no reason to wait for a track AudD misses: on a
        track recognized locally the right answer is known, so a wrong song at some speed (AudD's
        compilations) cannot set the speed (user's idea, 2026-12-05).
        """
        cal = self.calibration
        assert cal is not None
        assert passage.metadata is not None
        if not cal.check_sweep_allowed(self._clock()):
            return  # the daily limit: stays due for a later known track
        self.logger.info(
            "Speed calibration: learning the speed from scratch on %s, a track AudD knows "
            "(passage %s)",
            describe(passage.metadata),
            passage.short_id,
        )
        found = await self._speed_sweep(passage, pcm, window_end, expect=known, first=cal.estimate)
        if found is None and self._is_current(passage):
            self.logger.info(
                "Speed calibration: %s not found at any speed (AudD may not know this part of "
                "it): trying again on the next known track (passage %s)",
                describe(passage.metadata),
                passage.short_id,
            )

    def _noise_floor_measured(self) -> None:
        """Store a new measurement of the noise floor; log when the learned floor moved."""
        noise_floor = self.noise_floor
        assert noise_floor is not None  # only called with one
        learned, previous = noise_floor.learned, self._reported_floor
        if learned is not None and (previous is None or abs(learned - previous) >= 1.0):
            self._reported_floor = learned
            self.logger.info(
                "Noise floor %s: %.1f dBFS from %d quiet runs between music; "
                "silence <= %.1f dBFS, music again >= %.1f dBFS",
                "learned" if previous is None else f"moved from {previous:.1f}",
                learned,
                len(noise_floor.runs),
                noise_floor.silence_dbfs,
                noise_floor.resume_dbfs,
            )
        if self._save_noise_floor is not None:
            self._in_background(self._store_noise_floor(noise_floor.snapshot()))

    def _feed_noise_floor(
        self, noise_floor: NoiseFloor, level_dbfs: float, chunk_seconds: float
    ) -> None:
        """Feed the noise floor learner one chunk level (cheap)."""
        if noise_floor.feed(level_dbfs, chunk_seconds):
            self._noise_floor_measured()
        if not self._quiet_start_logged:
            self._log_quiet_start(noise_floor)

    def _log_quiet_start(self, noise_floor: NoiseFloor) -> None:
        """Log once when quiet music lowers the thresholds before the floor is learned."""
        quiet = noise_floor.start_floor <= DEFAULT_FLOOR_DBFS - QUIET_START_LOG_DB
        if not quiet or noise_floor.learned is not None:
            return
        self._quiet_start_logged = True
        self.logger.info(
            "Noise floor not learned yet and the music is quiet: silence <= %.1f dBFS, "
            "music again >= %.1f dBFS until it is (follows the music level)",
            noise_floor.silence_dbfs,
            noise_floor.resume_dbfs,
        )

    async def _store_noise_floor(self, snapshot: NoiseFloor) -> None:
        if self._save_noise_floor is None:
            return
        try:
            await self._save_noise_floor(snapshot)
        except Exception:
            self.logger.exception("Could not store the noise floor")

    async def _store_calibration(self) -> None:
        if self.calibration is None or self._save_calibration is None:
            return
        try:
            await self._save_calibration(self.calibration)
        except Exception:
            self.logger.exception("Could not store the speed calibration")

    @property
    def base_speed_percent(self) -> float:
        """Return the current AudD speed correction: the learned estimate or the setting."""
        if self.calibration is not None:
            return self.calibration.estimate
        return self.audd_speed_percent

    async def _keep_sample(  # noqa: PLR0913 - the speed is the sample's own
        self,
        wav: bytes,
        pcm: bytes,
        passage: Passage,
        window_end: float,
        outcome: str,
        *,
        speed: float,
    ) -> None:
        """Hand an AudD sample to the debug sink (if enabled). Never raises."""
        if self._save_sample is None:
            return
        try:
            info: dict[str, Any] = {
                "passage": passage.id,
                "attempt": passage.audd_attempts,
                "window_seconds": [round(max(0.0, window_end - SAMPLE_SECONDS), 1), window_end],
                "outcome": outcome,
                "speed_correction_percent": speed,
                "source_format": f"{self.fmt.sample_rate}Hz/{self.fmt.channels}ch/"
                f"{self.fmt.content_type}",
                **(await self._run_blocking(sample_stats, pcm, self.fmt)),
                "stream_holes": await self._holes(pcm),
            }
            await self._save_sample(wav, info)
        except Exception:
            self.logger.exception("Could not save the AudD debug sample")

    def _register_audd_failure(self, reason: str) -> None:
        self.audd_backoff_seconds = (
            AUDD_INITIAL_BACKOFF_SECONDS
            if self.audd_backoff_seconds <= 0
            else min(self.audd_backoff_seconds * 2, AUDD_MAX_BACKOFF_SECONDS)
        )
        self.audd_blocked_until = self.stream_seconds + self.audd_backoff_seconds
        self.logger.warning(
            "%s failed: %s; backing off %ds", self.service_name, reason, self.audd_backoff_seconds
        )

    @property
    def _audd_max_attempts(self) -> int:
        return AUDD_THOROUGH_MAX_ATTEMPTS if self.audd_thorough else AUDD_MAX_ATTEMPTS_PER_PASSAGE

    @property
    def _speed_factor(self) -> float:
        """Real (turntable) seconds per second of the original recording, from the correction."""
        return 1.0 + self.base_speed_percent / 100.0

    def _passage_factor(self, passage: Passage) -> float:
        """Return the speed factor for AudD's timecode and length here (the hit's sample)."""
        if passage.audd_hit_speed_percent is None:
            return self._speed_factor
        return 1.0 + passage.audd_hit_speed_percent / 100.0

    def _identify(  # noqa: PLR0913 - timing is optional and keyword-only
        self,
        passage: Passage,
        track_id: int,
        metadata: dict[str, Any],
        *,
        via: str,
        song_start_at: float | None = None,
        song_start_exact: bool = False,
        duration: TrackLength | None = None,
    ) -> None:
        """Mark the passage identified, report metadata and start learning."""
        self.logger.info(
            "Identified %s via %s after %.0fs (passage %s, AudD calls %d%s)",
            describe(metadata),
            via,
            passage.seconds,
            passage.short_id,
            passage.audd_attempts,
            f", calibration requests {passage.calibration_requests}"
            if passage.calibration_requests
            else "",
        )
        if self.pending_length is not None:
            pending_track, pending_seconds, _ = self.pending_length
            expected = _song_length(metadata)
            if (
                pending_track == track_id
                and passage.after_gap
                and not (
                    expected is not None
                    and pending_seconds >= expected.seconds - END_REACHED_SECONDS
                )
            ):
                self.logger.info(
                    "The gap before passage %s was not the end of %s (the same song came back "
                    "after %.0fs of it): no length observed",
                    passage.short_id,
                    describe(metadata),
                    pending_seconds,
                )
                self.pending_length = None
            else:
                self._commit_pending_length()
        if (predicted := passage.prediction) is not None:
            passage.prediction = None
            passage.contradicted = predicted
            passage.verify_sample = None
            passage.track_end_at = None  # the predicted track's end, not this one's
            self.logger.info(
                "RECORD CONTEXT: %s %s - %s was predicted; %s identified %s (passage %s)",
                predicted.position,
                predicted.artist,
                predicted.title,
                via,
                describe(metadata),
                passage.short_id,
            )
        passage.track_id = track_id
        passage.metadata = metadata
        previous = self._join_after_soft_boundary(passage, track_id)
        if (
            previous is not None
            and previous.song_start_at is not None
            and previous.song_start_exact
            and via == "local"
        ):
            # the same play went on. Its length is measured from the play's song start, not from
            # this part's own local position (a repeating chorus put Boney M. 34 s off, and its
            # length was then measured 37 s short). The timing keeps the local position: a live
            # medley goes on into the next song without a gap, and the end it predicts splits
            # them (Bee Gees live, 2026-11-25: How Deep Is Your Love into You Should Be Dancing).
            passage.play_song_start_at = previous.song_start_at - previous.closed_at
        passage.identified_locally = via == "local"
        passage.via, passage.outcome = via, None
        passage.confirmer.reset()
        passage.next_learn_at = passage.seconds + LEARN_INTERVAL_SECONDS
        passage.identified_at = passage.seconds
        if via == "local" and duration is None:
            self._ask_length(passage, metadata)
        self._set_track_timing(passage, song_start_at, duration)
        passage.song_start_exact = song_start_exact and song_start_at is not None
        if (
            via == "local"
            and not passage.song_start_exact
            and self._audd is not None
            and not metadata.get(POSITION_CHECKED)  # once per track, whatever AudD answered
        ):
            passage.position_checks_left = MAX_POSITION_CHECKS_PER_PASSAGE
        if not passage.song_start_exact:
            passage.position_lookups_left = LATER_POSITION_LOOKUPS  # keep the evidence
        else:
            passage.evidence.clear()  # not needed once identified
        if self._publish(self._report(passage, metadata)):
            self.shown_passage_id = passage.id
            passage.shown = self._last_report
            self.logger.info("Reported stream metadata: %s", describe(metadata))
            if self._records is not None:
                self._in_background(self._attach_record(passage, predicted))
        else:
            # MA declined: the source has metadata of its own, or the session is gone.
            self.logger.info("Music Assistant declined our metadata; recognition stopped")
            self.stopped = True

    def _ask_length(self, passage: Passage, metadata: dict[str, Any]) -> None:
        """Find the length of a locally recognized track: Apple's catalogue first, else the service."""
        apple_id = metadata.get("apple_music_id")
        if self._catalogue_length is not None and isinstance(apple_id, str) and apple_id:
            self._in_background(self._learn_catalogue_length(passage, apple_id))
        elif self._audd is not None and not metadata.get(LENGTH_CHECKED):
            # once per track: the service named it but knew no length
            passage.duration_checks_left = MAX_DURATION_CHECKS_PER_PASSAGE

    async def _learn_catalogue_length(self, passage: Passage, apple_id: str) -> None:
        """Store a locally recognized track's length from Apple's catalogue; else ask the service."""
        if self._catalogue_length is None:
            return
        length = await self._catalogue_length(apple_id)
        metadata = passage.metadata
        track_id = passage.track_id
        if not self._is_current(passage) or metadata is None or track_id is None:
            return
        if not _positive(length):
            self.logger.info(
                "Apple's catalogue has no length for %s (Apple id %s)", describe(metadata), apple_id
            )
            if self._audd is not None and not metadata.get(LENGTH_CHECKED):
                passage.duration_checks_left = MAX_DURATION_CHECKS_PER_PASSAGE
            return
        # an earlier "the service has no length" mark came from the wrong storefront: lift it
        stored = await self._run_blocking(self._db.set_catalogue_length, track_id, float(length))
        if not stored or not self._is_current(passage) or passage.metadata is not metadata:
            return
        metadata["duration_seconds"] = float(
            length
        )  # same object: a record lookup in flight stays valid
        metadata.pop(LENGTH_CHECKED, None)
        passage.duration_checks_left = 0
        self.logger.info(
            "Learned the length of %s from Apple's catalogue: %.0fs (passage %s)",
            describe(metadata),
            length,
            passage.short_id,
        )
        if passage.track_end_at is None and passage.song_start_at is not None:
            self._set_track_timing(passage, passage.song_start_at, _song_length(metadata))
            self._reshow(passage, metadata)

    def _reshow(self, passage: Passage, metadata: dict[str, Any]) -> None:
        """Report the passage again (new timing), keeping the names shown (the record's, if any)."""
        if self.shown_passage_id != passage.id:
            return
        base = dict(metadata)
        for field_name in ("artist", "title", "album", "artwork"):
            if passage.shown is not None and field_name in passage.shown:
                base[field_name] = passage.shown[field_name]
        if not self._publish(self._report(passage, base)):
            self.logger.info("Music Assistant declined our metadata; recognition stopped")
            self.stopped = True
            return
        passage.shown = self._last_report

    def _publish(self, report: dict[str, Any]) -> bool:
        """Report metadata to MA; remember it for the play history."""
        self._last_report = report
        return self._publish_to_ma(report)

    def _log_play(self, passage: Passage) -> None:
        """Report a closed passage to the play history (short unrecognized ones are left out)."""
        if self._play_log is None:
            return
        if passage.via is None and passage.seconds < MIN_UNKNOWN_SECONDS:
            return
        if (part_of := passage.continues) is not None and part_of[2] == passage.track_id:
            # a part of an earlier play: that entry grows (from its start to this part's end)
            self._play_log(
                PlayUpdate(
                    part_of[0],
                    {
                        "seconds": round(passage.started_wall + passage.seconds - part_of[1], 1),
                        "parts": [passage.id],
                    },
                )
            )
            return
        shown = passage.shown or passage.metadata or {}
        record = passage.record_tracks[0] if len(passage.record_tracks) == 1 else None
        if passage.prediction is not None:
            record = passage.prediction
        details: dict[str, Any] = {
            "passage": passage.short_id,
            "service": self.service_name,
            "song_start_exact": passage.song_start_exact,
            "after_gap": passage.after_gap,
        }
        if passage.song_start_at is not None and passage.track_end_at is not None:
            details["length_seconds"] = round(passage.track_end_at - passage.song_start_at, 1)
        names = ("artist", "title", "album", "artwork")
        if passage.metadata and any(passage.metadata.get(k) != shown.get(k) for k in names):
            # the names the service gave, shown on the page when the record's may not be
            details["service_metadata"] = {key: passage.metadata.get(key) for key in names}
        if len(passage.record_tracks) > 1:
            details["records"] = [f"{t.position} {t.release_title}" for t in passage.record_tracks]
        self._play_log(
            PlayRecord(
                passage_id=passage.id,
                started_at=passage.started_wall,
                seconds=round(passage.seconds, 1),
                track_id=passage.track_id,
                artist=_text(shown.get("artist")),
                title=_text(shown.get("title")),
                album=_text(shown.get("album")),
                artwork=_text(shown.get("artwork")),
                release_id=record.release_id if record is not None else None,
                position=record.position if record is not None else None,
                via=passage.via,
                outcome=passage.outcome,
                identified_after=round(passage.identified_at, 1)
                if passage.track_id is not None
                else None,
                requests=passage.audd_attempts,
                details=details,
            )
        )

    def _play_outcome(self, passage_id: str, **changes: Any) -> None:
        """Report a later change to a play in the history (e.g. a prediction's outcome)."""
        if self._play_log is not None:
            self._play_log(PlayUpdate(passage_id, changes))

    def _clear_stale_track(self, passage: Passage) -> None:
        """Stop showing an earlier passage's track once this passage is clearly something else."""
        if self.shown_passage_id is None or self.shown_passage_id == passage.id:
            return
        self._withdraw_shown_track(f"passage {passage.short_id} is not identified yet")

    def _withdraw_shown_track(self, reason: str) -> None:
        """Report the source placeholder instead of the track shown so far."""
        self.shown_passage_id = None
        if self._publish({PLACEHOLDER: True}):
            self.logger.info("No longer showing the previous track: %s", reason)
        else:
            self.logger.info("Music Assistant declined our metadata; recognition stopped")
            self.stopped = True

    def _in_background(self, coro: Coroutine[Any, Any, None]) -> None:
        """Run DB bookkeeping for an already closed passage without blocking the stream."""
        task = self._spawn(coro)
        self.background.add(task)
        task.add_done_callback(self.background.discard)

    async def _settle(self, passage: Passage) -> None:
        """
        Store where the song started in this play and correct the play it followed.

        Only with an exact song start (AudD timecode or a stored start of the matched play).
        On a gapless record the previous track ended where this song started: its windows
        past that moment are trimmed and its length is observed.
        """
        if (
            passage.settled
            or passage.track_id is None
            or passage.song_start_at is None
            or not passage.song_start_exact
        ):
            return
        passage.settled = True
        try:
            await self._run_blocking(
                self._db.set_song_start, passage.track_id, passage.id, passage.song_start_at
            )
            previous = passage.follows
            if previous is None:
                return
            passage.follows = None
            real_end = previous.closed_at + passage.song_start_at
            if passage.song_start_at < 0:
                # The previous play's windows past its real end hold this song: move them here.
                moved, removed = await self._run_blocking(
                    self._db.move_passage_tail,
                    previous.track_id,
                    previous.passage_id,
                    real_end,
                    float(SAMPLE_SECONDS),
                    (passage.track_id, passage.id, previous.closed_at),
                )
                self.logger.info(
                    "%s started %.0fs before the boundary: of the previous track's windows "
                    "past its real end, moved %d to this song and removed %d that held both "
                    "(passage %s)",
                    describe(passage.metadata),
                    -passage.song_start_at,
                    moved,
                    removed,
                    previous.passage_id[:8],
                )
            if previous.song_start_at is not None and previous.song_start_exact:
                length = real_end - previous.song_start_at
                expected = _song_length(passage.metadata or {})
                if (
                    previous.track_id == passage.track_id
                    and abs(length) <= CONTINUED_PLAY_SECONDS
                    and passage.identified_locally
                ):
                    # the same play went on through the end its stored length implied: that
                    # length was another edit's (an AudD hit replaces it in _ran_past_length)
                    if await self._run_blocking(self._db.distrust_duration, passage.track_id, None):
                        self.logger.info(
                            "%s played on past its stored length: that AudD length is no longer "
                            "used; a length measured at its real end will be (passage %s)",
                            describe(passage.metadata),
                            previous.passage_id[:8],
                        )
                elif previous.track_id == passage.track_id and not (
                    expected is not None and length >= expected.seconds - END_REACHED_SECONDS
                ):
                    # the same song again without a gap: the needle was moved back or ahead
                    # quickly (2026-12-05, When I Fall In Love: 101 s noted for a 185 s song)
                    self.logger.info(
                        "%s went on from another position at %.0fs of it: no length observed "
                        "(passage %s)",
                        describe(passage.metadata),
                        length,
                        previous.passage_id[:8],
                    )
                else:
                    await self._observe_length(previous.track_id, length)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception("Could not correct track timing (passage %s)", passage.short_id)

    def _commit_pending_length(self) -> None:
        """Record the length measured at the last gap (it was a real end, not a quiet moment)."""
        if self.pending_length is not None:
            track_id, seconds, threshold = self.pending_length
            self.pending_length = None
            self._in_background(self._observe_length(track_id, seconds, threshold))

    async def _observe_length(
        self, track_id: int, played_seconds: float, threshold: float | None = None
    ) -> None:
        """
        Record a length measured on this record, in turntable seconds as measured.

        threshold: the silence threshold of the gap that ended it (None: the next song's exact
        start ended it); only lengths measured at about the same threshold are compared.

        Not scaled by the AudD speed correction (until 2026-11-20 it was divided by it, so one
        track measured at -3 % and at -2 % gave lengths ~1 % apart that were never adopted).
        """
        seconds = played_seconds
        if seconds <= SAMPLE_SECONDS:
            return
        try:
            adopted = await self._run_blocking(
                self._db.record_observed_duration,
                track_id,
                seconds,
                OBSERVED_LENGTH_TOLERANCE_SECONDS,
                threshold,
                OBSERVED_TAIL_LENGTH_TOLERANCE_SECONDS,
            )
        except Exception:
            self.logger.exception("Could not record an observed length (track %d)", track_id)
            return
        if adopted is not None:
            self.logger.info("Track %d: observed length %.0fs adopted", track_id, adopted)
        else:
            self.logger.info("Track %d: observed length %.0fs noted", track_id, seconds)

    @staticmethod
    def _report(passage: Passage, metadata: dict[str, Any]) -> dict[str, Any]:
        """
        Return what to show in MA: the track's metadata plus, when known, the playback position.

        ``elapsed_seconds`` is the position in the song now (passage time since the song
        started), ``playback_duration_seconds`` the track length as it plays on this turntable
        (scaled by the speed correction, like the end guard). The stored metadata is not changed.
        """
        report = dict(metadata)
        if passage.song_start_at is not None:
            report["elapsed_seconds"] = max(0.0, passage.seconds - passage.song_start_at)
            if passage.track_end_at is not None:
                report["playback_duration_seconds"] = passage.track_end_at - passage.song_start_at
        return report

    # ---------------------------------------------------------------- record context

    @staticmethod
    def _played_length(track: CollectionTrack) -> float | None:
        """
        Return a collection track's length on the record (Discogs' nominal length, unscaled).

        Not scaled by the AudD speed calibration: that is the speed at which AudD finds an upload
        of a song, not the turntable's (2026-12-10: +1.1 % learned on a fresh provider, -1.6 % the
        day before, while the same tracks played exactly as long as on 21 Nov). A turntable's
        real deviation is ~1-2 %, a few seconds of a song, within the tolerances.
        """
        if not _positive(track.duration_seconds):
            return None
        return float(track.duration_seconds)

    def _played_its_length(
        self, track: CollectionTrack, played: float, known: tuple[float, bool] | None
    ) -> bool:
        """
        Return whether a play reached the track's end: measured > Discogs > service length.

        The service's length is often another edit's (2026-12-10, Al Stewart "Time Passages":
        264 s played on the compilation, Shazam's version shorter): a longer play counts. With no
        length at all, a play of NEIGHBOUR_MIN_SECONDS counts (the karaoke C1 had none): the next
        track is then shown, and learned only once a second sign confirms it.
        """
        if known is not None and known[1]:
            return self._ended_at(played, known[0], measured=True)
        if (nominal := self._played_length(track)) is not None:
            return self._ended_at(played, nominal, measured=False)
        if known is None:
            return played >= NEIGHBOUR_MIN_SECONDS
        # a compilation's edits often fade sooner (2026-12-10 side C: 184 s played of Shazam's
        # 203 s, 215 of 224, 291 of 313): up to SERVICE_LENGTH_SHORTER_FRACTION shorter counts
        early = max(RECORD_NOMINAL_EARLY_SECONDS, known[0] * SERVICE_LENGTH_SHORTER_FRACTION)
        return played - known[0] >= -early

    @staticmethod
    def _ended_at(played: float, expected: float, *, measured: bool) -> bool:
        """Return whether a play of this length reached the end of a track of that length."""
        early = RECORD_LENGTH_TOLERANCE_SECONDS if measured else RECORD_NOMINAL_EARLY_SECONDS
        return -early <= played - expected <= RECORD_LENGTH_TOLERANCE_SECONDS

    @staticmethod
    def _display(metadata: dict[str, Any], track: CollectionTrack) -> dict[str, Any]:
        """
        Return metadata with the names, album and cover of the user's record (user, 2026-12-10).

        Discogs writes names as they are printed on the record. A compilation track without its
        own artist on Discogs gets the release artist ("Various"): then the known artist stays.
        """
        shown = dict(metadata)
        if artist_key(track.artist) not in {"", "various"}:
            shown["artist"] = track.artist
        shown["title"] = track.title
        shown["album"] = track.release_title
        if track.cover_url:
            shown["artwork"] = track.cover_url
        return shown

    def _record_context_at_gap(self, passage: Passage, level: float, chunk_seconds: float) -> None:
        """At a real gap: confirm a predicted passage, or predict what follows an identified one."""
        if self._records is None or level <= DROPOUT_DBFS:
            self._recent_plays.clear()
            self._previous_record_tracks = ()
            return  # digital zeros: the source stopped, not the end of a track
        self._previous_record_tracks = passage.record_tracks
        song_end = passage.seconds - (self.gap.silence_seconds - chunk_seconds)
        self._remember_recent(passage, song_end + passage.intro_seconds)
        if (predicted := passage.prediction) is not None and not passage.identified:
            song_end += passage.intro_seconds  # the song began in the quiet before the passage
            expected = self._played_length(predicted)
            if predicted.guessed:
                # a record guessed from a search (guess.py): its length alone confirms nothing;
                # one recognition decides, as for a prediction that ended at another length
                self.logger.info(
                    "RECORD GUESS: predicted %s %s - %s on the guessed record %s ended after "
                    "%.0fs: confirmed only by a recognition (passage %s)",
                    predicted.position,
                    predicted.artist,
                    predicted.title,
                    predicted.release_title,
                    song_end,
                    passage.short_id,
                )
                expected = -1.0  # never "ended at its length" below
            elif expected is None and song_end >= NEIGHBOUR_MIN_SECONDS:
                windows, passage.early_windows = passage.early_windows, []
                holes, passage.early_holes = passage.early_holes, {}
                self._awaiting_neighbour = _AwaitingNeighbour(
                    passage, predicted, (windows, holes), song_end, self.gap.silence_dbfs
                )
                self.logger.info(
                    "RECORD CONTEXT: %s %s has no length on the record: learned once the next "
                    "passage is recognized as the track after it (passage %s)",
                    predicted.position,
                    predicted.title,
                    passage.short_id,
                )
                return
            if (
                expected is not None
                and expected >= 0
                and self._ended_at(song_end, expected, measured=False)
            ):
                windows, passage.early_windows = passage.early_windows, []
                holes, passage.early_holes = passage.early_holes, {}
                self._in_background(
                    self._learn_prediction(
                        passage,
                        predicted,
                        kept=(windows, holes),
                        song_end=song_end,
                        threshold=self.gap.silence_dbfs,
                        epoch=self._record_epoch,
                    )
                )
            else:
                if not predicted.guessed:
                    self.logger.info(
                        "RECORD CONTEXT: predicted %s %s - %s ended after %.0fs, its length on "
                        "the record is %s: not confirmed by its length (passage %s)",
                        predicted.position,
                        predicted.artist,
                        predicted.title,
                        song_end,
                        f"{expected:.0f}s" if expected is not None else "unknown",
                        passage.short_id,
                    )
                windows, passage.early_windows = passage.early_windows, []
                holes, passage.early_holes = passage.early_holes, {}
                sample, passage.verify_sample = passage.verify_sample, None
                if predicted.guessed and passage.prediction_checked:
                    sample = None  # the service was asked during the passage: not twice
                self._in_background(
                    self._confirm_otherwise(
                        passage,
                        predicted,
                        kept=(windows, holes),
                        song_end=song_end,
                        threshold=self.gap.silence_dbfs,
                        epoch=self._record_epoch,
                        sample=sample,
                    )
                )
            return
        if not passage.identified or not passage.record_tracks or passage.song_start_at is None:
            return
        length = song_end - passage.song_start_at
        known = None
        if passage.track_end_at is not None:
            known = (passage.track_end_at - passage.song_start_at, _measured(passage.metadata))
        self._in_background(
            self._prepare_prediction(
                passage.record_tracks, (length, known), self._record_epoch, passage.short_id
            )
        )

    async def _prepare_prediction(
        self,
        tracks: tuple[CollectionTrack, ...],
        ended: tuple[float, tuple[float, bool] | None] | None,
        epoch: int,
        source_id: str,
    ) -> None:
        """
        Find what follows these tracks on the record and show it when the next passage starts.

        ended: (played length, length known otherwise) of a passage that ended in a real gap;
        only tracks that played their length on the record count. None: no length check (a
        soft boundary or a confirmed prediction, both at the track's length already).
        """
        records = self._records
        if records is None:
            return
        try:
            following = await self._following(records, tracks, ended, source_id)
            shown = None if following is None else await records.for_display(following)
            if following is not None and shown is None:
                self.logger.info(
                    "RECORD CONTEXT: Discogs could not be reached to show %s: no prediction",
                    following.title,
                )
            if shown is None or epoch != self._record_epoch or self.stopped:
                return  # nothing to show, or a later boundary (or the side's end) came first
            passage = self.passage
            if passage is None:
                if self._side_ended():
                    return
                self._next_prediction = shown
                self.logger.info(
                    "RECORD CONTEXT: next on the record is %s %s - %s (shown when the music "
                    "resumes)",
                    shown.position,
                    shown.artist,
                    shown.title,
                )
            elif (
                passage.record_epoch == epoch
                and not passage.identified
                and passage.prediction is None
            ):
                self._apply_prediction(passage, shown)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception("Record context failed (passage %s)", source_id)

    async def _following(
        self,
        records: RecordSource,
        tracks: tuple[CollectionTrack, ...],
        ended: tuple[float, tuple[float, bool] | None] | None,
        source_id: str,
    ) -> CollectionTrack | None:
        """Return the one track that follows these on the record, or None (logged why)."""
        fitting = list(tracks)
        if ended is not None:
            length, known = ended
            fitting = [track for track in tracks if self._played_its_length(track, length, known)]
            if not fitting:
                self.logger.info(
                    "RECORD CONTEXT: %s ended after %.0fs, not at its length on the record: "
                    "no prediction (passage %s)",
                    tracks[0].title,
                    length,
                    source_id,
                )
                return None
        following = [await records.following(track) for track in fitting]
        nexts = [track for track in following if track is not None]
        if len(nexts) < len(following):
            self.logger.info(
                "RECORD CONTEXT: %s %s was the last track of the side: the next side waits "
                "for a recognition (passage %s)",
                fitting[0].position,
                fitting[0].title,
                source_id,
            )
            return None
        if len({title_key(track.title) for track in nexts}) != 1:
            self.logger.info(
                "RECORD CONTEXT: the records in the collection disagree on what follows %s: "
                "no prediction (passage %s)",
                fitting[0].title,
                source_id,
            )
            return None
        return nexts[0]

    def _apply_prediction(self, passage: Passage, track: CollectionTrack) -> None:
        """Show the predicted track for a passage that has just started (not identified yet)."""
        passage.prediction = track
        passage.record_tracks = (track,)
        # after a gap the song starts with the passage; a soft boundary opens it a guard late
        song_start = (
            -passage.intro_seconds if passage.after_gap else -float(TRACK_END_GUARD_SECONDS)
        )
        played = self._played_length(track)
        report = self._display({"artist": track.artist, "title": track.title, "uri": None}, track)
        report[PREDICTED] = True
        report["elapsed_seconds"] = max(0.0, passage.seconds - song_start)
        if played is not None:
            passage.track_end_at = song_start + played
            report["playback_duration_seconds"] = played
        if not self._publish(report):
            self.logger.info("Music Assistant declined our metadata; recognition stopped")
            self.stopped = True
            return
        self.shown_passage_id = passage.id
        passage.shown, passage.via, passage.outcome = (
            self._last_report,
            "Discogs",
            OUTCOME_PREDICTED,
        )
        self.logger.info(
            "RECORD CONTEXT: predicted %s %s - %s on %s (passage %s; not confirmed yet, no AudD)",
            track.position,
            report.get("artist"),
            track.title,
            track.release_title,
            passage.short_id,
        )

    async def _attach_record(  # noqa: C901, PLR0911, PLR0912, PLR0915 - guarded after each await
        self, passage: Passage, predicted: CollectionTrack | None
    ) -> None:
        """Find an identified passage's track in the collection; show the record's names."""
        records = self._records
        metadata = passage.metadata
        if records is None or metadata is None:
            return
        try:
            linked = metadata.get(DISCOGS_RELEASE_ID), metadata.get(DISCOGS_POSITION)
            track = None
            if isinstance(linked[0], int) and isinstance(linked[1], str):
                # linked on the page, or found on the record after an earlier play (see below)
                track = await records.track_at(linked[0], linked[1])
            length = metadata.get("duration_seconds")
            candidates = await records.candidates(
                str(metadata.get("artist") or ""),
                str(metadata.get("title") or ""),
                float(length) if isinstance(length, int | float) and length > 0 else None,
            )
            if track is not None:
                # a link decides alone only for a track on one record: a track that is also on
                # another record keeps both, and the play order decides (2026-12-12, Jim Croce:
                # every shared track was placed on the linked record while the other one played)
                candidates = [track] + [t for t in candidates if t.release_id != track.release_id]
            if not self._is_current(passage):
                return
            preferred = [predicted.release_id] if predicted is not None else []
            if self._record_release is not None and self._record_release not in preferred:
                preferred.append(self._record_release)
            if same := [track for track in candidates if track.release_id in preferred]:
                candidates = same  # the record in context decides between records
            else:
                # the record that plays, by a similar title ("Father Figure - Live") or another
                # act's name for the same title (a cover on a compilation)
                for release_id in preferred:
                    if on_record := await records.on_record(
                        release_id, str(metadata.get("title") or "")
                    ):
                        candidates = on_record
                        break
                if not self._is_current(passage):
                    return
            candidates = await self._in_play_order(records, candidates, passage.short_id)
            if not self._is_current(passage):
                return
            passage.record_tracks = tuple(candidates)
            self._confirm_by_neighbour(candidates)
            if not candidates:
                self.logger.debug("RECORD CONTEXT: %s is not in the collection", describe(metadata))
                return
            self.logger.info(
                "RECORD CONTEXT: %s is %s (passage %s)",
                describe(metadata),
                ", ".join(
                    f"{t.position} on {t.release_title} [{t.release_id}]" for t in candidates
                ),
                passage.short_id,
            )
            decided = len({track.release_id for track in candidates}) == 1
            if decided:
                chosen: CollectionTrack | None = candidates[0]
                self._record_release = candidates[0].release_id
                await self._take_record_name(passage, candidates[0])
                if not self._is_current(passage):
                    return
                if not candidates[0].guessed:  # nothing renamed backwards from a guess
                    await self._confirm_backwards(records, candidates[0], passage.short_id)
            else:
                # only shown: the records stay open for the play order and the length at the end
                # (no prediction, no link, nothing in the play history from a guess)
                chosen = await self._shown_of_several(records, candidates, track, passage)
            if chosen is None or not self._is_current(passage):
                return
            shown = await records.for_display(chosen)
            if (
                shown is None
                or not self._is_current(passage)
                or self.shown_passage_id != passage.id
                or passage.metadata is not metadata
            ):
                return
            if (
                decided
                and passage.track_end_at is None
                and passage.song_start_at is not None
                and _positive(shown.duration_seconds)
            ):
                self._set_track_timing(
                    passage,
                    passage.song_start_at,
                    TrackLength(float(shown.duration_seconds), LENGTH_RECORD),
                )
            if not self._publish(self._report(passage, self._display(metadata, shown))):
                self.logger.info("Music Assistant declined our metadata; recognition stopped")
                self.stopped = True
                return
            passage.shown = self._last_report
            self.logger.info(
                "Reported the record's names: %s %s - %s (%s)",
                shown.position,
                shown.artist,
                shown.title,
                shown.release_title,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception("Record context failed (passage %s)", passage.short_id)

    async def _take_record_name(self, passage: Passage, track: CollectionTrack) -> None:
        """
        Learn a track under its name on the record when the service added a version to it.

        2026-12-17, Long Way Down A3: Shazam named the piano intro of "Another Love" "Another Love
        (Instrumental Version)"; it was placed right, but learned under that name. Only the same
        act with a title that differs from the record's in its brackets, subtitle or spelling
        (similar_title, as the placing itself); the service's name stays an alias, so it still
        finds the track. A track already learned under the record's name gets this one merged into
        it when the passage closes (not while it still learns).
        """
        metadata = passage.metadata
        old_id = passage.track_id
        if (
            metadata is None
            or old_id is None
            or passage.merge_into is not None
            or not same_artist(track.artist, str(metadata.get("artist") or ""))
        ):
            return
        title = str(metadata.get("title") or "")
        if title_key(title) == title_key(track.title) or not similar_title(title, track.title):
            return
        other = await self._run_blocking(
            self._db.rename_track, old_id, str(metadata.get("artist") or ""), track.title
        )
        if not self._is_current(passage):
            return
        if other is not None:
            passage.merge_into = other
        # the passage knows the stored name too (checks compare later hits with it), in place:
        # the stale-result guards compare this dict by identity
        old_key = track_key(metadata)
        old_name = describe(metadata)
        metadata["title"] = track.title
        metadata[ALIASES] = sorted({*metadata.get(ALIASES, []), old_key} - {track_key(metadata)})
        self.logger.info(
            "RECORD CONTEXT: %s learned as the record names it: %s%s (passage %s)",
            old_name,
            track.title,
            "" if other is None else " (merged into that track when this play ends)",
            passage.short_id,
        )

    def _merge_into_record_name(self, passage: Passage) -> None:
        """Merge a closed passage's track into the one learned under the record's name."""
        keep, drop = passage.merge_into, passage.track_id
        if keep is None or drop is None or keep == drop:
            return
        passage.merge_into = None

        async def merge() -> None:
            moved = await self._run_blocking(self._db.merge_tracks, keep, drop)
            self.logger.info(
                "RECORD CONTEXT: merged %d learned windows of %s into the track named as on the "
                "record (passage %s)",
                moved,
                describe(passage.metadata),
                passage.short_id,
            )

        self._in_background(merge())

    async def _in_play_order(
        self, records: RecordSource, candidates: list[CollectionTrack], source_id: str
    ) -> list[CollectionTrack]:
        """
        Of a track on several records, keep those where it follows the previous passage's track.

        2026-12-11, Jim Croce: B1, B2, B3 of one record are also F1, E2, F3 of another; the
        order played tells them apart, so the next track can be predicted.
        """
        previous = self._previous_record_tracks
        if not previous or len({track.release_id for track in candidates}) < 2:
            return candidates
        nexts = set()
        for track in previous:
            if (following := await records.following(track)) is not None:
                nexts.add((following.release_id, following.position))
        in_order = [t for t in candidates if (t.release_id, t.position) in nexts]
        if not in_order or len(in_order) == len(candidates):
            return candidates
        self.logger.info(
            "RECORD CONTEXT: %s follows %s only on %s: that record plays (passage %s)",
            in_order[0].title,
            previous[0].title,
            ", ".join(f"{t.release_title} [{t.release_id}]" for t in in_order),
            source_id,
        )
        return in_order

    async def _shown_of_several(
        self,
        records: RecordSource,
        candidates: list[CollectionTrack],
        linked: CollectionTrack | None,
        passage: Passage,
    ) -> CollectionTrack | None:
        """
        Of a track still on several records, return the one to show, or None.

        Used when neither the play order nor the record in context decided. A track that opens a
        side: the record where it is the first track of a side (SIDE_START_MAX_INTO_SONG_SECONDS).
        Else the record played most (user, 2026-12-12: most likely the one on the turntable); on a
        tie (or without plays) the linked record; else None: nothing is shown from a record.
        """
        reason = ""
        if (
            passage.opens_side
            and passage.song_start_at is not None
            and passage.song_start_at >= -SIDE_START_MAX_INTO_SONG_SECONDS
        ):
            firsts = [track for track in candidates if await records.preceding(track) is None]
            if firsts and len(firsts) < len(candidates):
                candidates, reason = firsts, "the first track of a side, the side just started"
        counts = await records.play_counts(candidates)
        most = max(counts.values(), default=0)
        top = {release for release, count in counts.items() if count == most}
        if len({track.release_id for track in candidates}) == 1:
            pass  # the side start decided
        elif most and len(top) == 1:
            # guessed records (guess.py) count how common they are (Discogs owners, MusicBrainz
            # editions), not plays
            most_text = (
                f"the most common guess, {most}x"
                if candidates[0].guessed
                else f"played most, {most}x"
            )
            reason = f"{reason}, {most_text}" if reason else most_text
        elif linked is not None and linked.release_id in top:
            top = {linked.release_id}
            reason = f"{reason}, linked" if reason else "linked"
        else:
            return None
        chosen = next(track for track in candidates if track.release_id in top)
        self.logger.info(
            "RECORD CONTEXT: %s is on %d records; shown from %s [%s] (%s); the order played or "
            "the length decides later (passage %s)",
            chosen.title,
            len({track.release_id for track in passage.record_tracks}),
            chosen.release_title,
            chosen.release_id,
            reason,
            passage.short_id,
        )
        return chosen

    async def _confirm_otherwise(  # noqa: PLR0913 - one closed passage's whole state
        self,
        passage: Passage,
        predicted: CollectionTrack,
        *,
        kept: tuple[list[tuple[float, Fingerprints]], dict[float, int]],
        song_end: float,
        threshold: float,
        epoch: int,
        sample: tuple[float, bytes] | None,
    ) -> None:
        """
        Confirm a predicted play that ended at another length: ask once, else compare plays.

        See UNCONFIRMED_SAME_AUDIO_VOTES for the rules (user, 2026-12-10).
        """
        records = self._records
        if records is None:
            return
        try:
            hit = await self._ask_once(passage, predicted, sample)
            if hit is not None:
                await self._learn_what_was_heard(
                    passage,
                    predicted,
                    hit,
                    kept=kept,
                    song_end=song_end,
                    threshold=threshold,
                    epoch=epoch,
                )
                return
            await self._compare_with_last_play(
                passage, predicted, kept=kept, song_end=song_end, threshold=threshold, epoch=epoch
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception(
                "Could not confirm the predicted track (passage %s)", passage.short_id
            )

    async def _ask_once(
        self, passage: Passage, predicted: CollectionTrack, sample: tuple[float, bytes] | None
    ) -> dict[str, Any] | None:
        """Send a closed predicted passage's sample to AudD once; return a hit or None."""
        if self._audd is None or sample is None:
            return None
        if self.stream_seconds < self.audd_blocked_until:
            self.logger.info(
                "RECORD CONTEXT: AudD is in error backoff: %s %s not asked (passage %s)",
                predicted.position,
                predicted.title,
                passage.short_id,
            )
            return None
        window_end, pcm = sample
        speed = self._attempt_speed(1)
        passage.audd_attempts += 1
        self.last_audd_at = self.stream_seconds
        self.logger.info(
            "RECORD CONTEXT: asking AudD once whether %s %s played (sample %.0f-%.0fs at "
            "%+.1f%%, passage %s)",
            predicted.position,
            predicted.title,
            window_end - SAMPLE_SECONDS,
            window_end,
            speed,
            passage.short_id,
        )
        wav = await self._run_blocking(pcm_to_wav, pcm, self.fmt, speed)
        try:
            result = await self._ask_service(passage, wav)
        except asyncio.CancelledError:
            raise
        except Exception as err:  # noqa: BLE001 - any failure is an AudD failure, never fatal
            reason = str(err) if isinstance(err, RecognitionError) else type(err).__name__
            self._register_audd_failure(reason)
            await self._keep_sample(wav, pcm, passage, window_end, f"error: {reason}", speed=speed)
            return None
        self.audd_backoff_seconds = 0
        self.audd_blocked_until = 0.0
        if result is None or isinstance(result, NoMatch):
            reason = result.reason if isinstance(result, NoMatch) else "no result"
            self.logger.info(
                "RECORD CONTEXT: AudD: no match (%s) for %s %s (passage %s)",
                reason,
                predicted.position,
                predicted.title,
                passage.short_id,
            )
            await self._keep_sample(
                wav, pcm, passage, window_end, f"no match: {reason}", speed=speed
            )
            return None
        await self._keep_sample(
            wav, pcm, passage, window_end, f"hit: {describe(result)}", speed=speed
        )
        return result

    async def _learn_what_was_heard(  # noqa: PLR0913 - one closed passage's whole state
        self,
        passage: Passage,
        predicted: CollectionTrack,
        hit: dict[str, Any],
        *,
        kept: tuple[list[tuple[float, Fingerprints]], dict[float, int]],
        song_end: float,
        threshold: float,
        epoch: int,
    ) -> None:
        """Learn a closed predicted passage as what AudD heard: the predicted track or another."""
        records = self._records
        assert records is not None  # checked by the caller
        title = str(hit.get("title") or "")
        on_record = [
            track
            for track in await records.candidates(str(hit.get("artist") or ""), title)
            if track.release_id == predicted.release_id
        ] or await records.on_record(predicted.release_id, title)
        heard = next(
            (t for t in on_record if t.track_index == predicted.track_index),
            on_record[0] if on_record else None,
        )
        if heard is not None:
            self.logger.info(
                "RECORD CONTEXT: AudD heard %s; %s %s - %s on the record (passage %s)",
                describe(hit),
                heard.position,
                heard.artist,
                heard.title,
                passage.short_id,
            )
            await records.keep_unconfirmed(predicted, None)
            await self._learn_prediction(
                passage, heard, kept=kept, song_end=song_end, threshold=threshold, epoch=epoch
            )
            return
        # not on this record: the prediction was wrong; learn it under AudD's name
        self.logger.info(
            "RECORD CONTEXT: AudD heard %s, not %s %s on this record (passage %s)",
            describe(hit),
            predicted.position,
            predicted.title,
            passage.short_id,
        )
        windows, holes = kept
        track_id = await self._run_blocking(self._db.upsert_track, hit)
        self._play_outcome(
            passage.id,
            outcome=OUTCOME_NOT_CONFIRMED,
            via=str(hit.get("service") or self.service_name),
            track_id=track_id,
            artist=hit.get("artist"),
            title=hit.get("title"),
            album=hit.get("album"),
            artwork=hit.get("artwork"),
            release_id=None,
            position=None,
        )
        windows = [(end, hashes) for end, hashes in windows if self._storable(passage, hashes)]
        results = []
        if windows:
            results = await self._run_blocking(
                self._db.add_references,
                track_id,
                passage.id,
                [(max(0.0, end - SAMPLE_SECONDS), hashes) for end, hashes in windows],
                [holes.get(end) for end, _ in windows],
            )
        await self._run_blocking(
            self._db.prune_track,
            track_id,
            passage.id,
            MAX_PLAYS_PER_TRACK,
            float(LEARN_INTERVAL_SECONDS),
            MIN_UNIQUE_COVERAGE_SECONDS,
        )
        self.logger.info(
            "Learned %d references of %s as track %d (passage %s)",
            sum(1 for ref, _ in results if ref),
            describe(hit),
            track_id,
            passage.short_id,
        )

    async def _compare_with_last_play(  # noqa: PLR0913 - one closed passage's whole state
        self,
        passage: Passage,
        predicted: CollectionTrack,
        *,
        kept: tuple[list[tuple[float, Fingerprints]], dict[float, int]],
        song_end: float,
        threshold: float,
        epoch: int,
    ) -> None:
        """Follow the record's name when this play matches the last unconfirmed one; else keep it."""
        records = self._records
        assert records is not None  # checked by the caller
        windows = [
            (end, density_subset(hashes, UNCONFIRMED_DENSITY_DIVISOR))
            for end, hashes in kept[0][:UNCONFIRMED_KEPT_WINDOWS]
        ]
        last = await records.unconfirmed(predicted)
        if last is not None and abs(last.played_seconds - song_end) <= (
            OBSERVED_LENGTH_TOLERANCE_SECONDS
        ):
            votes = await self._run_blocking(
                same_audio_votes,
                last.windows,
                windows,
                float(SAMPLE_SECONDS),
                self.frame_seconds,
            )
            if votes >= UNCONFIRMED_SAME_AUDIO_VOTES:
                self.logger.info(
                    "RECORD CONTEXT: %s %s played again at the same place, length (%.0fs, last "
                    "time %.0fs) and music (%d shared hashes): following the record (passage %s)",
                    predicted.position,
                    predicted.title,
                    song_end,
                    last.played_seconds,
                    votes,
                    passage.short_id,
                )
                await records.keep_unconfirmed(predicted, None)
                await self._learn_prediction(
                    passage,
                    predicted,
                    kept=kept,
                    song_end=song_end,
                    threshold=threshold,
                    epoch=epoch,
                    earlier_length=(last.played_seconds, last.threshold),
                )
                return
            self.logger.info(
                "RECORD CONTEXT: %s %s ended at the same length as last time but shares only %d "
                "hashes with it (passage %s)",
                predicted.position,
                predicted.title,
                votes,
                passage.short_id,
            )
        if not windows:
            return
        await records.keep_unconfirmed(predicted, UnconfirmedPlay(song_end, threshold, windows))
        self._play_outcome(passage.id, outcome=OUTCOME_NOT_CONFIRMED)
        self.logger.info(
            "RECORD CONTEXT: %s %s not confirmed; nothing learned. This play (%.0fs) is kept: the "
            "record's name is followed if it plays again like this (passage %s)",
            predicted.position,
            predicted.title,
            song_end,
            passage.short_id,
        )

    def _remember_recent(self, passage: Passage, song_end: float) -> None:
        """Keep a passage closed by a real gap for _confirm_backwards (an unknown one's windows)."""
        kept = None
        if (
            passage.prediction is None
            and (not passage.identified or passage.title_doubted)
            and passage.early_windows
            and song_end >= NEIGHBOUR_MIN_SECONDS
        ):
            kept = (passage.early_windows, passage.early_holes)
            passage.early_windows, passage.early_holes = [], {}
        self._recent_plays.append(_RecentPlay(passage, kept, song_end, self.gap.silence_dbfs))

    async def _confirm_backwards(
        self, records: RecordSource, track: CollectionTrack, source_id: str
    ) -> None:
        """
        Find the passages before this record track on the record, afterwards (RECENT_PLAYS_...).

        Walks back over the kept plays, newest first; each must be the track before the last.
        """
        recent, expected = list(self._recent_plays), track
        self._recent_plays.clear()
        unknown: tuple[_RecentPlay, CollectionTrack] | None = None
        for play in reversed(recent):
            previous = await records.preceding(expected)
            if previous is None:
                return
            passage = play.passage
            if passage.prediction is not None:
                if _same_record_track(passage.prediction, previous) and unknown is not None:
                    await self._learn_between(*unknown, source_id)
                return  # a prediction is confirmed (or not) by its own rules
            if passage.identified:
                if not await self._placed_afterwards(records, play, previous, source_id):
                    return
                if unknown is not None:
                    await self._learn_between(*unknown, source_id)
                    unknown = None
            elif play.kept is not None and unknown is None:
                unknown = (play, previous)
            else:
                return
            expected = previous
        if (
            unknown is not None
            and unknown[0].passage.opens_side
            and await records.preceding(unknown[1]) is None
        ):
            # nothing played before it on this side: it opened the side, as its first track
            await self._learn_between(*unknown, source_id)

    async def _attach_afterwards(
        self,
        records: RecordSource,
        passage: Passage,
        previous: CollectionTrack,
        source_id: str,
    ) -> bool:
        """Match an identified closed passage to the record track before the next; True if so."""
        metadata = passage.metadata or {}
        tracks = passage.record_tracks
        if any(_same_record_track(t, previous) for t in tracks):
            if len({t.release_id for t in tracks}) == 1:
                return True  # already on this record
        elif tracks or not similar_title(str(metadata.get("title") or ""), previous.title):
            return False
        passage.record_tracks = (previous,)
        if passage.track_id is not None:
            await self._run_blocking(
                self._db.link_record_track, passage.track_id, previous.release_id, previous.position
            )
        changes: dict[str, Any] = {"release_id": previous.release_id, "position": previous.position}
        if (shown := await records.for_display(previous)) is not None:
            names = self._display(metadata, shown)
            changes.update({key: names.get(key) for key in ("artist", "title", "album", "artwork")})
        self._play_outcome(passage.id, **changes)
        self.logger.info(
            "RECORD CONTEXT: %s was %s %s on %s after all: the next track is the one after it "
            "(passage %s, found from passage %s)",
            describe(metadata),
            previous.position,
            previous.title,
            previous.release_title,
            passage.short_id,
            source_id,
        )
        return True

    async def _placed_afterwards(
        self, records: RecordSource, play: _RecentPlay, previous: CollectionTrack, source_id: str
    ) -> bool:
        """Match an identified closed passage to the track before the next one; True if so."""
        if not play.passage.record_tracks and await self._misnamed_before(
            records, play, previous, source_id
        ):
            return True
        return await self._attach_afterwards(records, play.passage, previous, source_id)

    def _record_track_metadata(self, track: CollectionTrack) -> dict[str, Any]:
        """Return the metadata a track learned under a record's name is stored with."""
        metadata = self._display({"artist": track.artist, "title": track.title}, track)
        metadata.update(
            uri=None,
            duration_seconds=track.duration_seconds,
            source="musicbrainz" if is_musicbrainz_number(track.release_id) else "discogs",
            discogs_release_id=track.release_id,
            discogs_position=track.position,
        )
        return metadata

    async def _misnamed_before(
        self, records: RecordSource, play: _RecentPlay, previous: CollectionTrack, source_id: str
    ) -> bool:
        """
        Rename a doubted passage before a record track to the track before it; True if done.

        The service's name is on none of the user's records, and it was in doubt: its position made
        no sense and no check answered (its windows are kept, not learned), or it contradicted the
        prediction of exactly this track. In 114 of 114 consecutive placed plays (2026-12-10..13)
        the play before position k was k-1 (Kurt Vile D1 named after a mix, Nat King Cole D4
        "Answer Me" for "Answer My Love", 2026-12-12).
        """
        passage = play.passage
        contradicted = passage.contradicted
        doubted = passage.title_doubted
        if not doubted and (contradicted is None or not _same_record_track(contradicted, previous)):
            return False
        old_id, old = passage.track_id, describe(passage.metadata)
        if doubted:
            if play.kept is None:
                return False  # too short to be learned
            await self._learn_between(play, previous, source_id)
        elif old_id is not None:
            new_id = await self._run_blocking(
                self._db.upsert_track, self._record_track_metadata(previous)
            )
            moved = await self._run_blocking(self._db.reassign_passage, old_id, passage.id, new_id)
            await self._run_blocking(
                self._db.link_record_track, new_id, previous.release_id, previous.position
            )
            self._play_outcome(passage.id, track_id=new_id)
            self.logger.info("RECORD CONTEXT: moved %d learned windows of %s", moved, old)
        passage.record_tracks = (previous,)
        changes: dict[str, Any] = {"release_id": previous.release_id, "position": previous.position}
        if (shown := await records.for_display(previous)) is not None:
            names = self._display(passage.metadata or {}, shown)
            changes.update({key: names.get(key) for key in ("artist", "title", "album", "artwork")})
        self._play_outcome(passage.id, **changes)
        self.logger.info(
            "RECORD CONTEXT: %s was %s %s on %s after all (the service's name was in doubt and is "
            "on none of your records; the next track is the one after it) (passage %s, found from "
            "passage %s)",
            old,
            previous.position,
            previous.title,
            previous.release_title,
            passage.short_id,
            source_id,
        )
        return True

    async def _learn_between(
        self, play: _RecentPlay, track: CollectionTrack, source_id: str
    ) -> None:
        """Learn an unidentified passage between the tracks before and after it on the record."""
        assert play.kept is not None  # only unidentified plays with windows wait here
        self.logger.info(
            "RECORD CONTEXT: unidentified passage %s lies between the track before it and the track "
            "after it: it is %s %s - %s (found from passage %s)",
            play.passage.short_id,
            track.position,
            track.artist,
            track.title,
            source_id,
        )
        await self._learn_prediction(
            play.passage,
            track,
            kept=play.kept,
            song_end=play.song_end,
            threshold=play.threshold,
            epoch=None,
        )
        changes: dict[str, Any] = {"release_id": track.release_id, "position": track.position}
        if self._records is not None and (shown := await self._records.for_display(track)):
            names = self._display({}, shown)
            changes.update({key: names.get(key) for key in ("artist", "title", "album", "artwork")})
            changes["via"] = "Discogs"
        self._play_outcome(play.passage.id, **changes)

    async def _confirm_at_side_end(
        self, waiting: _AwaitingNeighbour, *, only_if_last: bool = False
    ) -> None:
        """
        Learn a predicted track without a length when the side ends after it, as the record does.

        Two signs agree (user, 2026-12-10): the track before it on the record played to its end,
        and the side ends where the record's side ends (it is the last track there). A side end
        after any other track (the needle lifted) leaves it unconfirmed.

        only_if_last: the shorter silence after a side's last track; any other track keeps waiting
        for the next passage or the full side end.
        """
        track = waiting.track
        try:
            last = self._records is not None and await self._records.following(track) is None
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception("Record context failed (passage %s)", waiting.passage.short_id)
            last = False
        if only_if_last:
            if not last or self._awaiting_neighbour is not waiting:
                return  # not the last track, or the next passage has decided meanwhile
            self._awaiting_neighbour = None
        if not last:
            self._play_outcome(waiting.passage.id, outcome=OUTCOME_NOT_CONFIRMED)
            self.logger.info(
                "RECORD CONTEXT: the side ended after %s %s: it stays unconfirmed; nothing learned",
                track.position,
                track.title,
            )
            return
        self.logger.info(
            "RECORD CONTEXT: the side ended after %s %s, the last track of the side on the record "
            "(passage %s)",
            track.position,
            track.title,
            waiting.passage.short_id,
        )
        await self._learn_prediction(
            waiting.passage,
            track,
            kept=waiting.kept,
            song_end=waiting.song_end,
            threshold=waiting.threshold,
            epoch=None,
        )

    def _confirm_by_neighbour(self, candidates: list[CollectionTrack]) -> None:
        """Learn the waiting predicted passage if this track is the one after it on the record."""
        waiting = self._awaiting_neighbour
        if waiting is None:
            return
        self._awaiting_neighbour = None
        track = waiting.track
        if not any(
            c.release_id == track.release_id
            and c.track_index == track.track_index + 1
            and c.side == track.side
            for c in candidates
        ):
            self._play_outcome(waiting.passage.id, outcome=OUTCOME_NOT_CONFIRMED)
            self.logger.info(
                "RECORD CONTEXT: %s %s not confirmed: the next track is not the one after it on "
                "the record; nothing learned (passage %s)",
                track.position,
                track.title,
                waiting.passage.short_id,
            )
            return
        self._in_background(
            self._learn_prediction(
                waiting.passage,
                track,
                kept=waiting.kept,
                song_end=waiting.song_end,
                threshold=waiting.threshold,
                epoch=None,
            )
        )

    async def _learn_prediction(  # noqa: PLR0913 - one closed passage's whole state
        self,
        passage: Passage,
        track: CollectionTrack,
        *,
        kept: tuple[list[tuple[float, Fingerprints]], dict[float, int]],
        song_end: float,
        threshold: float,
        epoch: int | None,
        earlier_length: tuple[float, float] | None = None,
    ) -> None:
        """
        Learn a predicted passage under its name: confirmed by its end or by its neighbour.

        epoch: predict what follows it (its end confirmed it just now); None: its neighbour
        confirmed it, which is already playing. earlier_length: (seconds, threshold) of an
        earlier unconfirmed play of it, observed too.
        """
        windows, holes = kept
        try:
            metadata = self._record_track_metadata(track)
            track_id = await self._run_blocking(self._db.upsert_track, metadata)
            windows = [(end, hashes) for end, hashes in windows if self._storable(passage, hashes)]
            results = []
            if windows:
                results = await self._run_blocking(
                    self._db.add_references,
                    track_id,
                    passage.id,
                    [(max(0.0, end - SAMPLE_SECONDS), hashes) for end, hashes in windows],
                    [holes.get(end) for end, _ in windows],
                )
            # the song began after a real gap, with the passage or in its quiet intro just before
            await self._run_blocking(
                self._db.set_song_start, track_id, passage.id, -passage.intro_seconds
            )
            if earlier_length is not None:
                await self._observe_length(track_id, *earlier_length)
            await self._observe_length(track_id, song_end, threshold)
            await self._run_blocking(
                self._db.prune_track,
                track_id,
                passage.id,
                MAX_PLAYS_PER_TRACK,
                float(LEARN_INTERVAL_SECONDS),
                MIN_UNIQUE_COVERAGE_SECONDS,
            )
            self._play_outcome(passage.id, outcome=OUTCOME_CONFIRMED, track_id=track_id)
            self.logger.info(
                "RECORD CONTEXT: confirmed %s %s - %s (ended at %.0fs); learned %d "
                "references as track %d (passage %s)",
                track.position,
                metadata.get("artist"),
                track.title,
                song_end,
                sum(1 for ref, _ in results if ref),
                track_id,
                passage.short_id,
            )
            self._record_release = track.release_id
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception(
                "Could not learn the predicted track (passage %s)", passage.short_id
            )
            return
        if epoch is not None:
            await self._prepare_prediction((track,), None, epoch, passage.short_id)

    def _set_track_timing(
        self, passage: Passage, song_start_at: float | None, length: TrackLength | None
    ) -> None:
        """
        Remember where the song started and should end in passage time (the gapless guard).

        A local match's time shift is relative to the reference passage, which is assumed to
        start with the song (true for records with gaps; a few seconds off otherwise).
        """
        if song_start_at is None:
            return
        passage.song_start_at = song_start_at
        if length is None:
            self.logger.debug(
                "No track duration known: no end guard (passage %s)", passage.short_id
            )
            return
        duration = length.seconds
        # the service's length is in the recording's time; a length measured here, or the
        # record's own (see _played_length), is already turntable time
        factor = 1.0 if length.turntable_time else self._passage_factor(passage)
        end_at = song_start_at + duration * factor
        passage.length_trusted = length.turntable_time
        if passage.seconds > end_at + TRACK_END_GUARD_SECONDS:
            # The track already played longer than its duration says (another version or edit).
            if self._check_past_length(passage, duration):
                return
            self.logger.info(
                "%s is already playing longer than its known duration (%.0fs): "
                "no end guard for passage %s",
                describe(passage.metadata),
                duration,
                passage.short_id,
            )
            return
        passage.track_end_at = end_at
        self.logger.info(
            "Expected end of %s at %.0fs (song started at %.0fs, duration %.0fs) (passage %s)",
            describe(passage.metadata),
            end_at,
            song_start_at,
            duration,
            passage.short_id,
        )

    def _check_past_length(self, passage: Passage, duration: float) -> bool:
        """
        Return True when a song identified past its known length will be asked about.

        Its length is another edit's, or its name is wrong (Live In Paris 2026-12-22: "Careless
        Whisper" on side A locked in and named side A's songs for minutes): instead of learning on
        without an end guard, the service is asked whether it still plays (_length_check_first).
        """
        if self._audd is None:
            return False
        passage.past_length, passage.length_trusted = True, False
        passage.track_end_at = (
            passage.seconds + LENGTH_CHECK_AGAIN_SECONDS - TRACK_END_GUARD_SECONDS
        )
        self.logger.info(
            "%s is already playing longer than its known duration (%.0fs): asking "
            "every %.0fs whether it still plays (passage %s)",
            describe(passage.metadata),
            duration,
            LENGTH_CHECK_AGAIN_SECONDS,
            passage.short_id,
        )
        return True

    def _within_song(self, passage: Passage, window_end: float) -> bool:
        """Return whether a window lies within the identified song (with the tolerances)."""
        if (
            passage.song_start_at is not None
            and window_end - SAMPLE_SECONDS < passage.song_start_at - SONG_START_TOLERANCE_SECONDS
        ):
            return False
        return (
            passage.track_end_at is None
            or window_end <= passage.track_end_at - self._learn_guard(passage)
        )

    @staticmethod
    def _learn_limit(passage: Passage) -> int:
        """Seconds of a passage to learn at most: longer when the end guard knows the end."""
        if passage.track_end_at is not None and passage.song_start_exact:
            return MAX_LEARN_SECONDS_KNOWN_END
        return MAX_LEARN_SECONDS_PER_PASSAGE

    def _learn_guard(self, passage: Passage) -> int:
        """Seconds before the expected end at which learning stops."""
        if self.soft_boundaries and not _measured(passage.metadata):
            return UNCERTAIN_END_GUARD_SECONDS
        return TRACK_END_GUARD_SECONDS

    # ---------------------------------------------------------------- learning

    async def _learn(self, passage: Passage, pcm: bytes, window_end: float) -> None:
        try:
            if not await self._learned_enough(passage, window_end):
                hashes = await self._fingerprint(pcm, self._divisor(window_end))
                await self._store_reference(passage, hashes, window_end, await self._holes(pcm))
                if passage.position_lookups_left > 0 and self._is_current(passage):
                    await self._decide_position(passage, hashes, window_end)
                if self._local_end_check_due(passage, window_end) and await self._check_end_locally(
                    passage, hashes, window_end
                ):
                    return
            if self._duration_check_due(passage, window_end):
                await self._check_duration(passage, pcm, window_end)
            elif self._speed_check_due(passage, window_end):
                await self._check_speed(passage, pcm, window_end)
            elif self._title_check_due(passage):
                await self._check_title(passage, pcm, window_end)
            elif self._end_check_due(passage, window_end):
                await self._check_end(passage, pcm, window_end)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception("Could not learn window (passage %s)", passage.short_id)

    async def _learned_enough(self, passage: Passage, window_end: float) -> bool:
        """
        Return whether this window's part of the song is learned enough (see SKIP_LEARNED_PARTS).

        The part is the 6 s bucket of the window start's song position, as prune_track judges it.
        """
        track_id = passage.track_id
        if (
            not SKIP_LEARNED_PARTS
            or track_id is None
            or not passage.identified_locally
            or not passage.song_start_exact
            or passage.song_start_at is None
            or passage.position_lookups_left > 0  # deciding the position needs the fingerprints
        ):
            return False
        if passage.coverage is None or passage.coverage[0] != track_id:
            coverage = await self._run_blocking(
                self._db.play_coverage, track_id, passage.id, float(LEARN_INTERVAL_SECONDS)
            )
            if not self._is_current(passage) or passage.track_id != track_id:
                return False
            passage.coverage = (track_id, coverage)
        start = max(0.0, window_end - SAMPLE_SECONDS)
        bucket = round((start - passage.song_start_at) / LEARN_INTERVAL_SECONDS)
        if passage.coverage[1].get(bucket, 0) < MAX_PLAYS_PER_TRACK:
            return False
        passage.skipped_windows += 1
        if passage.skipped_windows == 1:
            self.logger.info(
                "Passage %s: not learning the parts of %s that %d earlier plays already cover",
                passage.short_id,
                describe(passage.metadata),
                MAX_PLAYS_PER_TRACK,
            )
        return True

    async def _decide_position(  # noqa: C901 - guarded after each await
        self, passage: Passage, query: Fingerprints, window_end: float
    ) -> None:
        """Add a learned window to the position evidence; adopt the song start once decisive."""
        passage.position_lookups_left -= 1
        local = await self._run_blocking(self._db.lookup, query, passage.id)
        if not self._is_current(passage) or passage.track_id is None:
            return
        await self._run_blocking(
            evidence_add,
            passage.evidence,
            query,
            local.rows,
            window_end - SAMPLE_SECONDS,
            True,  # noqa: FBT003 - a new lookup
            False,  # noqa: FBT003 - not dense
        )
        if not self._is_current(passage) or passage.track_id is None:
            return
        metadata = passage.metadata or {}
        starts = metadata.get(SONG_STARTS) or {}
        position, support = await self._run_blocking(
            evidence_position,
            passage.evidence,
            passage.track_id,
            starts,
            passage.continuation_start,
            CONTINUATION_TOLERANCE_SECONDS,
        )
        if not self._is_current(passage) or passage.track_id is None:
            return
        if passage.continuation_start is not None:
            if support >= CONTINUATION_CONFIRM_VOTES:
                position = SongPosition(passage.continuation_start, support, 0, 0)
                self.logger.info(
                    "Position of %s confirmed as the continuation of the play before the gap "
                    "(%d votes) (passage %s)",
                    describe(metadata),
                    support,
                    passage.short_id,
                )
            elif support > 0 or passage.evidence.lookups < CONTINUATION_PATIENCE_LOOKUPS:
                position = None  # wait: a loop elsewhere in the song must not win this early
        if position is None or (not position.decisive and position.lookups):
            if passage.position_lookups_left == 0:
                passage.evidence.clear()
                self.logger.info(
                    "Position of %s still undecided after %d lookups%s (passage %s)",
                    describe(metadata),
                    LATER_POSITION_LOOKUPS,
                    ""
                    if position is None
                    else f" (best {position.votes} votes, runner-up {position.rival_votes})",
                    passage.short_id,
                )
            return
        passage.position_lookups_left = 0
        passage.evidence.clear()
        if position.lookups:  # a confirmed continuation was logged above
            self.logger.info(
                "Position of %s decided later: song started at %.0fs (%d votes from %d lookups, "
                "runner-up %d) (passage %s)",
                describe(metadata),
                position.start_seconds,
                position.votes,
                position.lookups,
                position.rival_votes,
                passage.short_id,
            )
        passage.track_end_at = None
        self._set_track_timing(passage, position.start_seconds, _song_length(metadata))
        passage.song_start_exact = True
        passage.settled = False
        await self._settle(passage)
        if not self._is_current(passage):
            return
        if not self._publish(self._report(passage, metadata)):
            self.logger.info("Music Assistant declined our metadata; recognition stopped")
            self.stopped = True

    def _duration_check_due(self, passage: Passage, window_end: float) -> bool:
        """Return whether to ask AudD about a local hit now: its length or its position."""
        position_due = (
            passage.position_checks_left > 0
            and not passage.song_start_exact
            and passage.doubted_start is None  # an end check is planned already
            and passage.seconds >= passage.identified_at + POSITION_CHECK_DELAY_SECONDS
        )
        return (
            (passage.duration_checks_left > 0 or position_due)
            and window_end >= AUDD_FIRST_ATTEMPT_SECONDS
            and self._is_current(passage)
            and self._audd_wait_reason(passage) is None
        )

    def _title_check_due(self, passage: Passage) -> bool:
        return (
            passage.title_checks_left > 0
            and self._is_current(passage)
            and self._audd_wait_reason(passage) is None
        )

    def _end_check_due(self, passage: Passage, window_end: float) -> bool:
        return (
            passage.end_check_at is not None
            and window_end >= passage.end_check_at
            and self._is_current(passage)
            and self._audd_wait_reason(passage) is None
        )

    async def _check_end_safely(self, passage: Passage, pcm: bytes, window_end: float) -> None:
        try:
            await self._check_end(passage, pcm, window_end)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception("Could not check the end (passage %s)", passage.short_id)

    async def _check_end(  # noqa: PLR0911 - one return per outcome
        self, passage: Passage, pcm: bytes, window_end: float
    ) -> None:
        """
        Ask AudD whether the song ended where its first, distrusted timecode said.

        Another title that started after the passage began: the first timecode was right (a
        needle drop). The old play gets that song start, the passage closes at the new song's
        start (a soft boundary) and the new passage starts identified; its windows learned
        under the old name move to the new song, as after any soft boundary.
        """
        if await self._wait_for_clean_sample(passage, pcm):
            return  # the check stays due for a cleaner window
        passage.end_check_at = None
        passage.end_check_attempts += 1
        old_id, old_metadata, doubted = passage.track_id, passage.metadata, passage.doubted_start
        if old_id is None or old_metadata is None or doubted is None:
            return
        self.logger.info(
            "Asking AudD whether %s has ended (passage %s)",
            describe(old_metadata),
            passage.short_id,
        )
        hit = await self._try_audd(
            passage, pcm, window_end, speed=passage.audd_hit_speed_percent, holes_checked=True
        )
        if not self._is_current(passage) or passage.track_id != old_id:
            return
        if hit is None:
            if passage.end_check_attempts < END_CHECK_ATTEMPTS:
                # again once AudD may be asked: 30 s apart, not the slower cadence of attempts
                passage.end_check_at = window_end
                passage.next_audd_at = min(
                    passage.next_audd_at, passage.seconds + AUDD_MIN_INTERVAL_SECONDS
                )
            return
        if _same_song(hit, old_metadata):
            self.logger.info(
                "AudD still names %s: its first timecode was another edit's (passage %s)",
                describe(old_metadata),
                passage.short_id,
            )
            if passage.start_agreed:  # timed by two answers of another edit: back to start 0
                passage.start_agreed = False
                passage.track_end_at = None
                self._set_track_timing(passage, 0.0, _song_length(old_metadata))
                self._publish(self._report(passage, old_metadata))
            return
        # another song at the implied end: close the needle-drop play there
        timecode = hit_timecode(hit)
        new_start = (
            None if timecode is None else window_end - timecode * self._passage_factor(passage)
        )
        if new_start is None or not 0 < new_start < window_end:
            self.logger.info(
                "AudD now names %s, but not at a plausible position: keeping %s (passage %s)",
                describe(hit),
                describe(old_metadata),
                passage.short_id,
            )
            return
        new_id = await self._run_blocking(self._db.upsert_track, hit)
        metadata = await self._run_blocking(self._db.track_metadata, new_id) or hit
        if not self._is_current(passage) or passage.track_id != old_id or new_id == old_id:
            return
        self.logger.info(
            "AudD names %s from %.0fs: %s was a needle drop and ended there (passage %s)",
            describe(metadata),
            new_start,
            describe(old_metadata),
            passage.short_id,
        )
        await self._close_needle_drop(
            passage,
            new_id,
            metadata,
            new_start,
            f"{self.service_name} (end check)",
            _song_length(metadata, hit),
        )

    async def _close_needle_drop(  # noqa: PLR0913, PLR0917 - one step of two end checks
        self,
        passage: Passage,
        new_id: int,
        metadata: dict[str, Any],
        new_start: float,
        via: str,
        duration: TrackLength | None,
    ) -> None:
        """Close this play at new_start, the next song's start: the doubted timecode was right."""
        doubted = passage.doubted_start
        if doubted is None:
            return
        # the first timecode was right: this play started there
        passage.song_start_at, passage.song_start_exact = doubted, True
        passage.track_end_at = new_start
        await self._settle(passage)
        if not self._is_current(passage):
            return
        await self._open_next_song(
            passage, new_id, metadata, new_start, via=via, duration=duration, exact=True
        )

    async def _open_next_song(  # noqa: PLR0913 - the next song and how it was found
        self,
        passage: Passage,
        new_id: int,
        metadata: dict[str, Any],
        new_start: float,
        *,
        via: str,
        duration: TrackLength | None,
        exact: bool,
    ) -> None:
        """
        Close the play at its track_end_at and open the next passage as the song found there.

        The one step every "is the next song there?" check ends with: the end check of a needle
        drop (by the service or the stored plays) and the length check of a song past its length.
        """
        closed_at = passage.seconds
        self._end_at_track_end(passage)
        following = self.passage
        if following is None:
            return
        self._identify(
            following,
            new_id,
            metadata,
            via=via,
            song_start_at=new_start - closed_at,
            song_start_exact=exact,
            duration=duration,
        )
        await self._settle(following)

    def _local_end_check_due(self, passage: Passage, window_end: float) -> bool:
        implied = passage.implied_end_at
        return (
            LOCAL_END_CHECK
            and implied is not None
            and passage.doubted_start is not None
            and not passage.song_start_exact
            and implied + LOCAL_END_CHECK_FROM_SECONDS
            <= window_end
            <= implied + LOCAL_END_CHECK_UNTIL_SECONDS
            and self._is_current(passage)
        )

    async def _next_song_evidence(
        self, evidence: TimelineEvidence, local: LocalLookup, old_id: int
    ) -> tuple[Coherence | None, dict[str, Any] | None]:
        """
        Return the accepted evidence of another track than old_id, with its metadata.

        This track's own plays may hold the next song's start too (a play whose end came late),
        so the best single reference can be this track itself: the strongest other track counts.
        """
        candidate, metadata = local.best, local.metadata
        if (
            candidate is not None
            and candidate.track_id != old_id
            and candidate.best_votes >= STRONG_VOTES
            and candidate.ratio >= STRONG_RATIO
            and (candidate.moments is None or candidate.moments >= STRONG_MIN_MOMENTS)
        ):
            found = await self._run_blocking(evidence_best, evidence, candidate.track_id, 0, None)
            return found, metadata
        coherence: Coherence | None = None
        for track_id in await self._run_blocking(
            other_tracks, local.rows, old_id, LOCAL_END_CHECK_CANDIDATES
        ):
            found = await self._run_blocking(
                evidence_best, evidence, track_id, COHERENT_ORDINARY_VOTES, COHERENT_LARGE_VOTES
            )
            if found is not None and (coherence is None or found.votes > coherence.votes):
                coherence = found
        if coherence is None or coherence.votes < COHERENT_VOTES:
            return None, None
        if coherence.lookups < COHERENT_LOOKUPS:
            return None, None
        return coherence, await self._run_blocking(self._db.track_metadata, coherence.track_id)

    async def _check_end_locally(
        self, passage: Passage, query: Fingerprints, window_end: float
    ) -> bool:
        """
        Look for the next song where a distrusted AudD timecode said this one would end.

        Two independent witnesses agree then: AudD's first timecode plus its length, and the
        stored plays of the next song (its start in this passage). Return True if the play was
        closed there; no AudD request is needed.
        """
        old_id, old_metadata, implied = passage.track_id, passage.metadata, passage.implied_end_at
        if old_id is None or old_metadata is None or implied is None:
            return False
        if passage.end_evidence is None:
            passage.end_evidence = TimelineEvidence(self.frame_seconds, self._timed)
        evidence = passage.end_evidence
        local = await self._run_blocking(self._db.lookup, query, passage.id)
        if not self._is_current(passage) or passage.track_id != old_id:
            return False
        await self._run_blocking(
            evidence_add,
            evidence,
            query,
            local.rows,
            window_end - SAMPLE_SECONDS,
            True,  # noqa: FBT003 - a new lookup
            self._divisor(window_end) < DENSITY_DIVISOR,
        )
        if not self._is_current(passage) or passage.track_id != old_id:
            return False
        coherence, metadata = await self._next_song_evidence(evidence, local, old_id)
        if (
            not self._is_current(passage)
            or passage.track_id != old_id
            or coherence is None
            or metadata is None
        ):
            return False
        new_start, _ = _local_song_start(metadata, coherence)
        if (
            new_start is None
            or not 0 < new_start < window_end
            or abs(new_start - implied) > NEEDLE_DROP_END_TOLERANCE_SECONDS
        ):
            self.logger.info(
                "Local end check: %s plays here, but from %s, not near the end AudD's first "
                "timecode implied (%.0fs) (passage %s)",
                describe(metadata),
                "?" if new_start is None else f"{new_start:.0f}s",
                implied,
                passage.short_id,
            )
            return False
        self.logger.info(
            "Recognized %s locally from %.0fs (%d votes), where AudD's first timecode said %s "
            "would end (%.0fs): a needle drop, no AudD needed (passage %s)",
            describe(metadata),
            new_start,
            coherence.votes,
            describe(old_metadata),
            implied,
            passage.short_id,
        )
        await self._close_needle_drop(
            passage,
            coherence.track_id,
            metadata,
            new_start,
            "local (end check)",
            _song_length(metadata),
        )
        return True

    def _agreeing_start(self, passage: Passage, hit: dict[str, Any], window_end: float) -> bool:
        """
        Trust the doubted song start when a second answer puts the song start at the same moment.

        A needle drop gives a start far before the passage; one timecode is distrusted (another
        edit?), two that agree are most likely a needle drop (0.3, 2026-12-23: Olivia Dean, Bing &
        Bowie: positions were left at 0 although the title check heard the same start).
        """
        doubted, timecode = passage.doubted_start, hit_timecode(hit)
        if (
            doubted is None
            or timecode is None
            or passage.song_start_exact
            or passage.metadata is None
        ):
            return False
        start = window_end - timecode * self._passage_factor(passage)
        if abs(start - doubted) > POSITION_AGREEMENT_SECONDS:
            return False
        # Two answers from one catalogue entry also agree when it is another edit (In The Air
        # Tonight 2026-11-20: AudD's 7:18 edit for the 5:13 single): the start sets the position
        # shown, but is stored only once a gap (_confirm_start_by_gap) or an end check
        # (_close_needle_drop) confirms it; those, not an end guard, end the play.
        self.logger.info(
            "Two answers put the start of %s %.0fs before this passage: showing it as a needle "
            "drop until the end check (passage %s)",
            describe(passage.metadata),
            -doubted,
            passage.short_id,
        )
        passage.track_end_at = None
        self._set_track_timing(passage, doubted, _song_length(passage.metadata))
        passage.track_end_at = None  # no end guard: the end checks and a gap decide, as before
        passage.start_agreed = True
        return True

    async def _check_title(  # noqa: PLR0911 - every outcome returns early
        self, passage: Passage, pcm: bytes, window_end: float
    ) -> None:
        """Ask AudD once more about a title that came with an implausible timecode."""
        if await self._wait_for_clean_sample(passage, pcm):
            return  # the check stays due for a cleaner window
        passage.title_checks_left -= 1
        old_id, old_metadata = passage.track_id, passage.metadata
        if old_id is None or old_metadata is None:
            return
        self.logger.info(
            "Checking the title %s with AudD once more (passage %s)",
            describe(old_metadata),
            passage.short_id,
        )
        hit = await self._try_audd(
            passage, pcm, window_end, speed=passage.audd_hit_speed_percent, holes_checked=True
        )
        if not self._is_current(passage) or passage.track_id != old_id:
            return
        if hit is None:
            self._title_check_unanswered(passage, old_metadata)
            return
        if _same_song(hit, old_metadata):
            self.logger.info(
                "AudD confirms %s (passage %s)", describe(old_metadata), passage.short_id
            )
            agreed = self._agreeing_start(passage, hit, window_end)
            await self._end_title_doubt(passage)
            if agreed and self._is_current(passage) and passage.metadata is not None:
                self._publish(self._report(passage, passage.metadata))
            return
        factor = self._passage_factor(passage)
        timecode = hit_timecode(hit)
        start = None if timecode is None else window_end - timecode * factor
        if start is None or start < -LOCAL_START_PRIOR_SECONDS:
            self.logger.info(
                "AudD now names it %s, but not at a plausible position either: keeping %s "
                "(passage %s)",
                describe(hit),
                describe(old_metadata),
                passage.short_id,
            )
            await self._end_title_doubt(passage)
            return
        new_id = await self._run_blocking(self._db.upsert_track, hit)
        metadata = await self._run_blocking(self._db.track_metadata, new_id) or hit
        if not self._is_current(passage) or passage.track_id != old_id or new_id == old_id:
            return
        moved = await self._run_blocking(self._db.reassign_passage, old_id, passage.id, new_id)
        self.logger.info(
            "AudD names it %s with a plausible position (song started at %.0fs): not %s; "
            "moved %d learned windows (passage %s)",
            describe(metadata),
            start,
            describe(old_metadata),
            moved,
            passage.short_id,
        )
        passage.track_end_at = None
        passage.settled = False
        passage.learning_capped = False
        self._identify(
            passage,
            new_id,
            metadata,
            via=f"{self.service_name} (title checked)",
            song_start_at=start,
            song_start_exact=True,
            duration=_song_length(metadata, hit),
        )
        await self._settle(passage)
        await self._end_title_doubt(passage)

    def _title_check_unanswered(self, passage: Passage, metadata: dict[str, Any]) -> None:
        """No answer is no confirmation: keep the doubt and ask again later (a few times)."""
        passage.title_checks_unanswered += 1
        if passage.title_checks_unanswered < MAX_UNANSWERED_TITLE_CHECKS:
            passage.title_checks_left = 1
        self.logger.info(
            "No answer about the title %s (%d/%d): still in doubt, not learned yet (passage %s)",
            describe(metadata),
            passage.title_checks_unanswered,
            MAX_UNANSWERED_TITLE_CHECKS,
            passage.short_id,
        )

    async def _end_title_doubt(self, passage: Passage) -> None:
        """Learn the windows kept while the title was in doubt (the check answered)."""
        if not passage.title_doubted or not self._is_current(passage):
            return
        passage.title_doubted = False
        await self._store_early_windows(passage)

    async def _check_duration(  # noqa: C901, PLR0911, PLR0912, PLR0915 - each reason to stop returns early
        self, passage: Passage, pcm: bytes, window_end: float
    ) -> None:
        """Ask AudD once about a locally recognized track: its length, or where the song started."""
        if await self._wait_for_clean_sample(passage, pcm):
            return  # the check stays due for a cleaner window
        for_length = passage.duration_checks_left > 0
        if for_length:
            passage.duration_checks_left -= 1
        else:
            passage.position_checks_left -= 1
        self.logger.info(
            "Asking AudD for the %s of %s (recognized locally) (passage %s)",
            "length" if for_length else "position",
            describe(passage.metadata),
            passage.short_id,
        )
        hit = await self._try_audd(passage, pcm, window_end, holes_checked=True)
        if hit is None:
            # The track is known already: retry soon, not at the slow cadence of later attempts
            # to identify an unknown passage (the stream-wide minimum interval still applies).
            passage.next_audd_at = min(
                passage.next_audd_at, passage.seconds + AUDD_FAST_INTERVAL_SECONDS
            )
            return
        if not self._is_current(passage) or passage.metadata is None:
            return
        passage.duration_checks_left = 0  # AudD answered: no further checks this passage
        passage.position_checks_left = 0
        duration = hit.get("duration_seconds")
        if not _same_recording(hit, passage.metadata):
            self.logger.info(
                "AudD names it %s, not %s: keeping the local recognition, %s not stored "
                "(passage %s)",
                describe(hit),
                describe(passage.metadata),
                "length" if for_length else "position",
                passage.short_id,
            )
            return
        track_id = passage.track_id
        if for_length and not _positive(duration):
            self.logger.info(
                "AudD reports no length for %s; not asked again", describe(passage.metadata)
            )
            if track_id is not None:
                await self._run_blocking(self._db.mark_length_checked, track_id)
            return
        if track_id is None:
            return
        if for_length:
            await self._run_blocking(self._db.upsert_track, hit)  # fills only empty fields
        else:
            # asked once per track: an answer that cannot be used (another edit) is not asked again
            await self._run_blocking(self._db.mark_position_checked, track_id)
        metadata = await self._run_blocking(self._db.track_metadata, track_id)
        if metadata is None or not self._is_current(passage):
            return
        passage.metadata = metadata
        if for_length:
            self.logger.info(
                "Learned the length of %s via AudD: %.0fs (passage %s)",
                describe(metadata),
                duration,
                passage.short_id,
            )
        timecode = hit_timecode(hit)
        local = passage.uncertain_local_start
        raw = None if timecode is None else window_end - timecode * self._passage_factor(passage)
        hit_start: float | None
        if raw is not None and local is not None and abs(raw - local) <= POSITION_AGREEMENT_SECONDS:
            # two independent witnesses put the song start at the same moment: a needle drop
            hit_start, exact = raw, True
            self.logger.info(
                "AudD and the local evidence agree: %s started %.0fs before this passage "
                "(passage %s)",
                describe(metadata),
                -raw,
                passage.short_id,
            )
        else:
            hit_start, exact = self._audd_song_start(
                passage,
                track_id,
                metadata,
                window_end,
                timecode,
                duration=_song_length(metadata, hit),
            )
        if not for_length:
            passage.title_checks_left = 0  # recognized locally: the title is not in doubt
            passage.title_doubted = False
        # a position answer that is not trusted is probably another edit: keep the stored length
        length_hit = hit if for_length or exact else None
        song_start_at = hit_start if exact else passage.song_start_at
        passage.track_end_at = None
        self._set_track_timing(passage, song_start_at, _song_length(metadata, length_hit))
        if exact:
            passage.song_start_exact = True
            passage.position_lookups_left = 0
            passage.settled = False
            await self._settle(passage)
        self._reshow(passage, metadata)  # the record's names stay (a length hit is the service's)

    def _storable(self, passage: Passage, hashes: Fingerprints) -> bool:
        """Return False (and log) for a window too dense to be real music."""
        landmarks = sum(len(positions) for positions in hashes.values())
        if landmarks <= MAX_LANDMARKS_PER_REFERENCE:
            return True
        self.logger.warning(
            "Not learning a window with %d landmarks (max %d; abnormal input?) (passage %s)",
            landmarks,
            MAX_LANDMARKS_PER_REFERENCE,
            passage.short_id,
        )
        return False

    async def _store_early_windows(self, passage: Passage) -> None:
        """Store the lookup windows of a just-identified passage as references."""
        if passage.title_doubted:
            return  # kept until the title check answers (_end_title_doubt)
        windows, passage.early_windows = passage.early_windows, []
        holes, passage.early_holes = passage.early_holes, {}
        within = [(end, hashes) for end, hashes in windows if self._within_song(passage, end)]
        if len(within) < len(windows):
            self.logger.info(
                "Not learning %d early windows outside %s (passage %s)",
                len(windows) - len(within),
                describe(passage.metadata),
                passage.short_id,
            )
        windows = [(end, hashes) for end, hashes in within if self._storable(passage, hashes)]
        windows = [
            (end, hashes) for end, hashes in windows if not await self._learned_enough(passage, end)
        ]
        if not windows or not self._is_current(passage) or passage.track_id is None:
            return
        results = await self._run_blocking(
            self._db.add_references,
            passage.track_id,
            passage.id,
            [(max(0.0, end - SAMPLE_SECONDS), hashes) for end, hashes in windows],
            [holes.get(end) for end, _ in windows],
        )
        stored = [(ref, count) for ref, count in results if ref]
        if stored:
            self.logger.info(
                "Learned %d early references: %s passage=%s refs=%d-%d landmarks=%d "
                "covering %.0f-%.0fs",
                len(stored),
                describe(passage.metadata),
                passage.short_id,
                stored[0][0],
                stored[-1][0],
                sum(count for _, count in stored),
                max(0.0, windows[0][0] - SAMPLE_SECONDS),
                windows[-1][0],
            )
        await self._prune(passage)

    async def _holes(self, pcm: bytes) -> int:
        """Return the number of stream holes in a window (see stream_holes)."""
        return (await self._hole_stats(pcm))[0]

    async def _hole_stats(self, pcm: bytes) -> tuple[int, float]:
        """
        Count a window's stream holes in a worker thread (12 s of PCM: real work on the HA Blue).

        The same window is often asked about twice (AudD check, then learning): the last answer
        is kept for the same PCM object.
        """
        if self._hole_cache is not None and self._hole_cache[0] is pcm:
            return self._hole_cache[1]
        stats: tuple[int, float] = await self._run_blocking(
            stream_holes, pcm, self.fmt, AUDD_HOLE_MIN_SECONDS
        )
        self._hole_cache = (pcm, stats)
        return stats

    async def _store_reference(
        self, passage: Passage, hashes: Fingerprints, window_end: float, holes: int | None = None
    ) -> None:
        if not self._is_current(passage) or passage.track_id is None:
            return
        if not self._storable(passage, hashes):
            return
        if passage.title_doubted:
            if len(passage.early_windows) < MAX_EARLY_WINDOWS:
                passage.early_windows.append((window_end, hashes))
                if holes is not None:
                    passage.early_holes[window_end] = holes
            return
        reference_id, count = await self._run_blocking(
            self._db.add_reference,
            passage.track_id,
            passage.id,
            max(0.0, window_end - SAMPLE_SECONDS),
            hashes,
            holes,
        )
        if reference_id:
            self.logger.info(
                "Learned local reference: %s passage=%s ref=%d landmarks=%d at=%.0fs",
                describe(passage.metadata),
                passage.short_id,
                reference_id,
                count,
                window_end - SAMPLE_SECONDS,
            )
            await self._prune(passage)

    async def _prune(self, passage: Passage) -> None:
        """Keep MAX_PLAYS_PER_TRACK plays per part of the track, dropping covered older plays."""
        if not self._is_current(passage) or passage.track_id is None:
            return
        removed = await self._run_blocking(
            self._db.prune_track,
            passage.track_id,
            passage.id,
            MAX_PLAYS_PER_TRACK,
            float(LEARN_INTERVAL_SECONDS),
            MIN_UNIQUE_COVERAGE_SECONDS,
        )
        if removed:
            self.logger.info(
                "Removed %d references of older plays of %s (keeping %d plays per part of it)",
                removed,
                describe(passage.metadata),
                MAX_PLAYS_PER_TRACK,
            )
