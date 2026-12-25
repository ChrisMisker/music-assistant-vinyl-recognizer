# What to expect

Recognition is not instant: the provider needs to hear a piece of each track first. Measured on a
real turntable (November and December 2026, dozens of record sides; new music identified by
AudD, Shazam was measured separately):

| Situation | Title appears after | Requests to a service |
|---|---|---|
| **A track you have never played** | with Shazam from about **12 seconds** (measured on samples; not yet over whole sessions); with AudD alone usually **24–33 seconds**; on some records 1–2.5 minutes, or later while Shazam is turning requests away | usually 1, with Shazam 2 (a second look before it is learned, unless your record backs the name); on some records 2–5 |
| **A track you have played before** (recognized locally) | often **4–8 seconds**, usually within **20 seconds** (e.g. 100 minutes of one LP, four sides: every track after 4–19 s, no request) | 0 |
| **The next track on a side, with Discogs** | as soon as it starts, when the previous track ended where the record says (during a long quiet intro already in the silence) | with Shazam 1 check the first time (0 once learned); with AudD alone 0 |
| **The needle dropped in the middle of a known track** | 8–25 seconds; the position in the song up to about 10 seconds later | 0 (once 1, when the position stays uncertain) |
| **A track no service identifies** | not shown; the provider keeps trying while it plays | Shazam: every 30 s, up to 40 per track; AudD alone: every 30 s at first, then every 90 s, up to 20 |

**Honest notes:** services know some recordings only in parts, and how fast they answer differs
per record. Shazam sometimes refuses for a while (up to an hour in our tests); then new tracks are
named late or not at all on that play, unless AudD is set up as well. A track no service
identifies is never learned (unless Discogs predicted and confirmed it), so it won't be recognized
locally either. An unstable connection between the turntable input and Music Assistant (audio
dropouts) costs recognitions too.

Why it takes this long:
- The first local looks happen after **4 and 8 seconds** of a track (on what has been heard so
  far), then after 12 seconds and every 6 seconds after that.
- Shazam is asked after the first 12 seconds of a new track. AudD often doesn't recognize the
  first part of a track (the intro), so with AudD alone the provider waits until ~24 seconds.
  Both are asked again later if needed.
- With Shazam, a new name that none of your records backs is shown at once, but learned only when a second answer
  (about half a minute later) agrees: one stray answer does not teach the provider a wrong name. When your record is
  known and an answer names a song that is not on the side playing, the record's track stays shown until a second
  answer agrees.
- On vinyl, every play sounds slightly different, so local recognition collects evidence over a
  few lookups before it is sure (only evidence that lines up in time with an earlier play
  counts). This avoids showing a wrong title.

So: **the first time you play a record, expect about half a minute per track before the title
shows. The next times tracks are recognized locally, often within 4 to 8 seconds and usually
within 20, without asking any service.**

## Tips for the best results

What we learned from many test sessions on a real turntable:

- **Play a side from the start the first time.** The provider learns each track while it plays,
  and the service's answer tells it where in the song it is. A track first heard from its
  beginning gets learned completely, with the right start and length.
- **Let tracks play to the end.** What you skip is not learned, so a later play from that point
  needs a service again. At the end of a track (the silence, or the next track starting) the
  provider also measures the track's real length on your record.
- **Play a record twice if you can.** The second play is usually recognized locally and stores a
  second set of fingerprints (two plays per track are kept), which makes later recognition more
  reliable. On records without silence between tracks it also measures each track's length a
  second time, so track changes are detected at the right moment.
- **Add your records to your Discogs collection** (optional): you see your own pressing's names
  and cover, and the next track on a side right away. See [Discogs](discogs.md).
- **Keep *Faster recognition at the start of known tracks* on.** In our tests about 50 % more
  tracks were recognized locally with it, with fewer requests, for about 25 % more disk space.
- **Give your turntable's audio a stable connection to Music Assistant.** When the stream drops
  out (e.g. a weak Wi-Fi link to the device with the line-in), short dropouts are ignored, but a
  dropout of 10 seconds or more looks like the end of the track: the rest is treated as a new
  track and may cost an extra request. A wired connection or a good Wi-Fi signal helps.
- **With AudD alone (Shazam off), the first record may take a few minutes per title** while the
  provider calibrates the speed AudD needs for your turntable (automatic). If AudD keeps missing
  many tracks after that, check your turntable's speed (see [Questions](faq.md)). Shazam and local
  recognition do not need it.
- **Dropping the needle in the middle of a track is fine** once the track has been learned: it is
  recognized locally, usually within 20–30 seconds, and the position in the song follows a little
  later.

[Back to the README](../README.md)
