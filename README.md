# Vinyl Recognizer

A Music Assistant audio-analysis provider that recognizes the music playing on a **live audio
source**, such as a turntable on a line-in, and shows the title, artist, album and artwork on
your player. It learns your music as you play it, so records you have played before are
recognized **locally**, without any external service.

> **AudD discovers. Local fingerprints remember. Music Assistant displays.**

> **Status: beta.** Tested end to end on many hours of real vinyl: new and known records, live and
> gapless sides, needle drops, Wi-Fi dropouts and restarts, but so far on one setup. It has known
> limitations (see below). Feedback is very welcome: it decides when this becomes 1.0.
>
> **It requires Music Assistant 2.11 or later** (until 2.11.0 is out: the 2.11 beta or Nightly).

## Why this recognizer

- **Privacy first.** Records you have played before are recognized on your own server, so no
  audio of them leaves your home; only music it doesn't know yet is sent to AudD as a short
  sample (details under [Privacy](#privacy)). No telemetry, no other accounts, and the
  fingerprints it learns are never uploaded or shared.
- **Official APIs only.** New music is identified through AudD's documented API (a paid service with a free trial) with
  your own token, used within its terms. No unofficial or reverse-engineered services that can break
  or get blocked without warning.
- **Lightweight, also on simple hardware.** Developed and tested on a Home Assistant Blue (a 2019
  ARM board). Fingerprinting takes about half a second of one CPU core per 12 seconds of music and
  runs at low priority, so playback isn't disturbed. It adds one Python package (SciPy) to Music
  Assistant and nothing else: no add-on, container, external service, machine-learning model or
  database server (the fingerprints live in one SQLite file). Heavy work stays out of Music
  Assistant's main loop.
- **More than a title.** Besides title, artist, album and artwork it knows the track's length and
  where you are in the song, so Music Assistant and players that support it show a progress bar
  with position and length, also after you drop the needle in the middle of a track.
- **It gets better and cheaper the more you play:** fewer AudD requests every time, and known
  records are named within seconds.

## What's new

**0.13.0** (2026-12-10)
- For Music Assistant 2.11 or later. No database upgrade: everything learned is kept.
- **Live records:** the position in the song is found more often (AudD gets up to 5 tries, was 2),
  and a length measured on your record is adopted sooner, so the next title on a live side comes
  on time.
- **Needle drops:** a doubted position is kept when the track ends where it said, and after a
  needle drop into a new track the next, known track is recognized locally at the change.
- **Measured lengths are compared fairly** with the learned silence threshold (lengths measured
  before 0.13 are not reused, so a gapless side may need one or two plays to be on time again).
- **New button: Forget the learned speed** (advanced), to calibrate the AudD speed from scratch.
- **New: a hardware guide** for getting your turntable into Music Assistant: [Hardware](docs/hardware.md).

**0.12.0** (2026-12-05)
- **Automatic speed calibration:** AudD finds your music without setting a speed correction. The
  first time AudD misses a track, the same sample is tried at other speeds (a one-off of up to
  usually about 10, at most about 25 requests per source); later identifications refine the speed.
- **Automatic silence detection:** the provider learns the noise level between tracks of each
  source, so track changes are found on any turntable, preamp or input level.
- **The title goes sooner when a side has ended:** after 12 seconds of silence (was 30).
- **Smoother playback while recognizing:** the short hiccups some listeners heard while an unknown
  track was being looked up, or right after it, are almost all gone (one left in about 2 hours of
  test records, against about eight in one unknown 7-minute track before). See the CHANGELOG.
- **Track lengths from AudD that are wrong are corrected:** a track that plays on past the length
  AudD reported (another edit of the song) no longer gets a false track change at every play; a
  quiet moment inside a song, or moving the needle back within it, is no longer taken as its end.
- **Fewer requests to Deezer:** stored covers are no longer checked again at every start.
- **Lighter:** the fingerprint code is now part of the provider instead of a package that also
  loaded plotting and image libraries: about 27 MB less memory in Music Assistant and shorter
  pauses for Python's memory clean-up. The fingerprints are exactly the same; nothing is learned
  again.

**0.11.0** (2026-12-04)
- **Known records are named sooner:** the first local look now comes after 4 and 8 seconds (was
  12). In replays of all test recordings about 45 % of known tracks were named after 4 or 8 s.
- **New tracks get their AudD name a few seconds sooner;** about 1 to 2 % more AudD requests.
- **Lighter:** parts of a track that two earlier plays already cover are not learned again.
- **Live records and needle drops:** a known track whose position in the song is unknown asks AudD
  once where it is, so the next title on a live side no longer comes minutes late.
- Fixed: a quick early match could name the wrong track (seen once); it now needs evidence from
  more than one moment of sound. Same database format as 0.10, no upgrade.

All changes: [CHANGELOG.md](CHANGELOG.md) and the
[GitHub releases](https://github.com/ChrisMisker/music-assistant-vinyl-recognizer/releases).

## How it works

1. You play a record through a live source in Music Assistant (for example the line-in of a
   **Sendspin** device).
2. The provider listens. Silence between tracks marks a track change; on records without
   silence it uses the track's length.
3. A track it has heard before is recognized **locally**, from its own fingerprint database: no
   internet, no cost.
4. An unknown track is identified by **[AudD](https://audd.io)** from a short sample, and then
   learned while it plays, so next time it is recognized locally.
5. Title, artist, album, artwork and the position in the song appear on the player.

**What to expect:** the first time you play a record, about half a minute per track before the
title shows (usually one AudD request). After that, tracks are recognized locally, often within
4 to 20 seconds, for free. More in [What to expect and tips](docs/what-to-expect.md).

## Requirements

- **Music Assistant 2.11 or later** (until 2.11.0 is out: the 2.11 beta or Nightly).
- A **live audio source that allows audio analysis**, for example the line-in of a *Sendspin*
  device or *VBAN Receiver*. Hardware suggestions (a USB turntable on an ESP32-S3, the Apollo
  CAST PRO-1, VBAN from a computer): [Hardware](docs/hardware.md).
- An **AudD API token** to identify music that hasn't been learned yet. AudD is a paid service
  with a **free trial** (300 requests in 14 days, no credit card); after that the smallest plan is
  $5/month for 1,000 requests. Get a token at [dashboard.audd.io](https://dashboard.audd.io).
  Learning 10 LPs takes roughly 100–400 requests; replaying them is (nearly) free. Without a token,
  everything already learned is still recognized. Details:
  [AudD: costs and requests](docs/audd.md).

## Installation

The provider comes from the Music Assistant **Community Catalog**, which is off on a new
Music Assistant installation:

1. In Music Assistant, open **Settings → Marketplace**.
2. Open the **⋮** menu (top right) and **enable the community catalog** (you need the admin role).
3. Go to the **Audio analysis** tab, find **Vinyl Recognizer** (marked
   *Community* and *Beta*) and choose **Add**.
4. In the provider's settings, choose your turntable input under **Audio sources to recognize**
   (a source that does not allow audio analysis is greyed out: turn that on in the source's own
   settings first) and enter your **AudD API token**.
5. Play a record. The first time each track goes to AudD (about half a minute); after that it is
   recognized locally. Most turntables run a little fast or slow, and AudD is very sensitive to
   that: from 0.12 the provider **calibrates the speed by itself** the first time AudD misses a
   track (a one-off of usually about 10, at most about 25 extra requests), so the first title may take a few minutes.
   If you already know a correction that works, enter it under *Speed correction for AudD* and no
   calibration requests are spent (see [Questions](docs/faq.md)).

Updates of the provider come through the Marketplace as well.

## Privacy

- **Only audio of music that isn't recognized locally** is sent to AudD: one sample of about
  12 seconds of mono audio per request, together with your API token. A track may need several
  requests (at most 20, see [How many requests to expect](docs/audd.md)),
  so several samples of the same track can be sent, also once or a few times shortly after AudD
  identified it, to check the title or the end of a needle-dropped track. Nothing else is sent.
- **Known tracks are recognized locally**, without AudD. Two exceptions, only once per track: a
  known track whose length is not stored yet (for example one learned before version 0.9) gets
  **one** AudD request (one ~12-second sample), and from 0.11 a known track whose position in the
  song is not known (for example an old play of a live record, or after you dropped the needle in
  the middle of it) gets one too, so the provider knows where it ends. From 0.13, when AudD misses
  that position sample (common on live records), it is tried up to 5 times while the track plays
  (was 2), and again on a later play until AudD has answered once. After that, no audio of it is
  sent anywhere.
- **Speed calibration** (from 0.12, on by default): the first time AudD misses a track, that one
  ~12-second sample is sent again at other speeds (usually about 10 times, at most about 25), to find the
  speed AudD needs for your turntable. This happens once per source. When AudD then misses 3
  tracks in a row, the next track that is recognized locally is sent once more to check the
  speed, and only if AudD no longer names it is the speed searched again on that track (at most
  twice a day). Also on request: *Check the learned speed again* in the settings, or *Forget the learned speed* (from 0.13) to start from scratch. The learned speed is
  stored on your server, in `speed_calibration.json` in the provider's data folder.
- **Silence detection** (from 0.12): the noise level measured in the gaps between tracks (a few
  numbers per source, no audio) is stored in `noise_floor.json` in the provider's data folder.
  Nothing is sent.
- The **local fingerprints are computed by this provider** (Panako-style fingerprints) and are
  stored only on your Music Assistant
  server, in `vinyl_recognizer/fingerprints.sqlite3` in its data folder. They are never
  uploaded or shared.
- **Covers from Deezer** are checked with one small request without audio (a HEAD request to
  the cover link AudD returned) when AudD identifies a track and its cover comes from Deezer, because
  Deezer sometimes answers with an empty "no cover" image; such a cover is then left out.
  Other cover services are never contacted by the provider. (Your player loads the cover image
  itself, as for any artwork in Music Assistant.)
- Music Assistant shows the recognized metadata on the player and does not store it in its
  library.

## Disk space

The fingerprint database lives on your Music Assistant server and **grows as you play new
music**: about 1.25 MB per 3-minute track (two plays of each track are kept), so roughly
**125 MB for 10 records and 1.25 GB for 100 records**. It is included in Home Assistant backups,
and removing the provider deletes it. Details: [Disk space](docs/disk-space.md).

## More documentation

- [Hardware: getting your turntable into Music Assistant](docs/hardware.md)
- [What to expect and tips for the best results](docs/what-to-expect.md)
- [AudD: costs and how many requests to expect](docs/audd.md)
- [Settings](docs/settings.md)
- [Limitations](docs/limitations.md): records without silence between tracks, live versions,
  the album AudD reports, and more
- [Questions](docs/faq.md): a new turntable, another pressing, AudD missing many tracks (speed)
- [Troubleshooting and log lines](docs/troubleshooting.md)
- [Disk space](docs/disk-space.md)

## Licence

[Apache License 2.0](LICENSE), the same licence as Music Assistant.

The fingerprint code (`vinyl_recognizer/panako.py`) is adapted from
[audalign](https://github.com/benfmiller/audalign) by Ben Miller (MIT licence) and the
spectrogram of [matplotlib](https://matplotlib.org) (matplotlib licence); both licences are
included in that file.

*Developed by Chris Misker, with the help of [Claude Code](https://claude.com/claude-code).*

## Development

Release history: [CHANGELOG.md](CHANGELOG.md).

Tests run without Music Assistant installed: `uv sync && uv run pytest`. The `scripts/` folder
holds the maintainer's tools (deploy to a test server, fetch logs and recordings, offline replays
and regression runs); configure them with `.deploy.env` (see `.deploy.env.example`).
