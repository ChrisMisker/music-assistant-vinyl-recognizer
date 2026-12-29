"""
Every threshold of the recognition engine, with why it has its value.

One place to read and tune them: the engine's parts read them as ``rules.NAME`` at call
time, so a test (monkeypatch) or an experiment (replay_recording.py --set NAME=VALUE)
changes a value everywhere at once. Grouped by subject; each comment says what the value
does and the incident or measurement behind it.
"""

from __future__ import annotations

from ..fingerprints import DENSITY_DIVISOR, SILENCE_FLOOR_DBFS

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
# A song with no length from any source (2026-12-26, Bee Gees *The Many Faces Of*, a live LP: Shazam's answers had no
# Apple id, Discogs no durations, applause but no gap between the songs: A1's and B1's names stayed through their whole
# sides and the next songs were learned under them). With a free service it is asked the same way whether it still
# plays: first this long after the song started, then every LENGTH_CHECK_AGAIN_SECONDS while it does (at most
# LENGTH_CHECK_ATTEMPTS times); the next song needs its name twice, as above.
UNKNOWN_LENGTH_FIRST_CHECK_SECONDS = 90.0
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
# A gap is counted in parts of a chunk (0.3, 2026-12-24): with whole 1 s chunks a silence needed
# about 3 s to fill two quiet chunks, so 2-3 s silences went unseen. Roger Whittaker, a needle
# moved twice (2.25 s and 2.5 s of silence): A8 showed as A5 for 116 s, A3 as A7 for 61 s. Over
# the 52 checked recordings (truth.json), quarter-chunk parts found 7 more gaps: 5 real track
# changes (Olivia Dean, gapless-ish sides), 0 inside a song, 2 at a session's edge. Audio
# resuming is still judged per whole chunk: a crackle in the lead-in groove must not open a
# passage (with quarters there, 35 gaps at silences' edges and 3 inside songs).
GAP_PARTS_PER_CHUNK = 4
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
# With the next track of the record predicted, that track is shown instead (0.3, 2026-12-24: a
# soft intro of 20 s+ counted as silence, Roger Whittaker's Dirty Old Town) until the music
# resumes or RECORD_SIDE_END_SILENCE_SECONDS end the side (Record.show_waiting_prediction).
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
# A second opinion (a free service's name the record does not back, Song.ask_second_opinion) that
# names another song asks once more; this many answers against it keep the name unlearned for the
# play (2026-12-24 case library: the tie-breaker kept The Ronettes' Sleigh Ride against a cover),
# or, when they name the same track of the record playing, replace it with that track (2026-12-24:
# Freemasons for S&G's For Emily, The War on Drugs for the Bee Gees, Coldplay's O for Always In My
# Head; the Discogs tracklist is the truth, a service's lone name is not).
SECOND_OPINION_ANSWERS_AGAINST = 2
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
# A new session of the same source (a player switch restarts the analysis session; so does the
# source going idle and back) carries on the record in context when the previous session ended at
# most this long ago (Live In Paris, 2026-11-19: side A played again 3.5 min after the previous
# session ended; within one session the record stays in context through any silence).
RECORD_HANDOVER_MAX_SECONDS = 600.0
# ... but after the last track of a side (as the record says) this much silence already confirms
# it: the turntable may be stopped soon after it (12 s, the side end until 2026-12-10)
RECORD_LAST_TRACK_SILENCE_SECONDS = 12.0
# Python's full garbage collection pauses all of Music Assistant (~0.3 s on the HA Blue, ~1 s on an
# HA Green, quiet_gc.py). It waits for a silence that is expected to last (0.3, 2026-12-24: after
# WITHDRAW_AFTER_SILENCE_SECONDS it fell into the soft intro of Dirty Old Town and onto the start
# of From Both Sides Now, gaps of 12-25 s within a side): this much silence after the side's last
# track (as the record says); else RECORD_SIDE_END_SILENCE_SECONDS, with or without a record
# (Record.full_collection_silence). Without a record it was WITHDRAW_AFTER_SILENCE_SECONDS (12 s, the
# withdraw time reused in 0.2.5) until 2026-12-29: issue #5 had two ~1 s full walks 3-4 s before the
# music resumed (a needle move, a record change), and in 826 resumed silences of 256 sessions
# (2026-12-10..28) a walk at 12 s had the music back within 3 s 51 times, at 30 s 4 times. Since
# 2026-12-25 it also waits until the frozen heap grew by a quarter (quiet_gc.FULL_AFTER_GROWTH)
FULL_GC_AFTER_LAST_TRACK_SECONDS = 3.0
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
# "Thorough" (advanced setting, user's testing): every 30 s, cap 40. Shazam always runs thorough
# (2026-12-25, user's choice; measured on 52 folders: +8/+29 requests, ~5 %, named the first track of
# a gapless live side that the 90 s cadence never named), so the setting is AudD's.
AUDD_FIRST_ATTEMPT_SECONDS = 24
AUDD_FAST_ATTEMPTS = 3
AUDD_FAST_INTERVAL_SECONDS = 30
AUDD_SLOW_INTERVAL_SECONDS = 90
AUDD_MAX_ATTEMPTS_PER_PASSAGE = 20
AUDD_THOROUGH_MAX_ATTEMPTS = 40
# Stream-wide: never two AudD calls closer than this, whatever the passages do.
AUDD_MIN_INTERVAL_SECONDS = 30
# a free service (Shazam): the same until measured lower (2026-12-29 experiment: 8)
FREE_SERVICE_MIN_INTERVAL_SECONDS = 30
# Speed correction per attempt (2026-11-20, Barry White singles in the AudD dashboard): AudD holds
# several uploads of one recording, mastered ~1-2 % apart in speed, and accepts a sample only within
# ~±0.5-1 % of the one it matches, so no single correction finds them all. Retries therefore go
# through these offsets (in AUDD_SPEED_STEP_PERCENT steps) from the configured correction: the
# setting itself every other attempt (a miss from a scratch or a stream hole gets a second chance),
# slower first (most hits so far were on the slow side). 0 % steps switch it off. AudD only: Shazam
# samples all go at 0 % (vary_speed=False; 2026-12-25: +1 % samples hit 0 of 29, all-0 % found the
# same songs with fewer requests and splits).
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
# ...except a service's start inside the quiet audio just before the passage (a quiet intro
# below the silence threshold, CAST_PRO-1 line-in 2026-12-26: 11/11 right against checked truth,
# scratchpad edit_rule_check.py): at least QUIET_INTRO_MIN_SECONDS of it, the start at most
# QUIET_INTRO_START_SLACK_SECONDS before the quiet audio began.
QUIET_INTRO_MIN_SECONDS = 5
QUIET_INTRO_START_SLACK_SECONDS = 25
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
# Plays that ended on no record are placed on a record found later (user 2026-12-28: the tracks
# a guess was found with stayed without it: Otis Redding 1-3, all of the Moody Blues): at most
# this many recent ones, started at most this long before (the guess's own sequence gap).
PLACE_EARLIER_PLAYS = 6
PLACE_EARLIER_WITHIN_SECONDS = 20 * 60.0

# -- doubting a service answer with a prediction (2026-12-29, measured before building) --
# The prediction check heard the song the soft boundary just closed, at a timecode within this many
# seconds of its length on the record: the sample held that song's last seconds, not this passage's
# song (Live In Paris B4 2026-12-23: Lady Marmalade at 356 s of its 356 s, its 402 s edit's length
# let it re-open for 63 s over Careless Whisper). Kept: the prediction; asked again.
PREVIOUS_TAIL_SECONDS = 10.0
# A known song whose learned plays hold its first UNHEARD_START_SECONDS, which this passage's
# lookups (at least UNHEARD_MIN_LOOKUPS from its start, after a gap) gave at most
# UNHEARD_MAX_VOTES, is not what plays: a service answer naming it against a prediction is not
# taken (Bee Gees D5 2026-12-26: Shazam named D3, learned 3 min before, 3 times; 0 votes).
# Accidental votes grow with the lookups (NKC Sings With The Trio B2 2026-12-29: 1 after 5, 2 after
# 10-15, 3 after 30, the last prediction check); a replay of a learned start is accepted locally at
# >= 6 first. 3 instead of 1: identical on the 78 measured folders (2026-12-29).
UNHEARD_START_SECONDS = 20.0
UNHEARD_MIN_LOOKUPS = 3
UNHEARD_MAX_VOTES = 3
