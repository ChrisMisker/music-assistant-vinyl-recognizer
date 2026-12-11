# Changelog

## 0.1.0 (2026-12-11)

First release of **Vinyl Recognizer** (beta): recognizes the records you play on a live audio source
in Music Assistant, and remembers them. Requires Music Assistant 2.11 or later (until 2.11.0 is
out: the 2.11 beta or Nightly).

- **Shazam, free and on by default.** New music is identified by Shazam, without an account or
  key. Only a Shazam fingerprint of a 12-second sample is sent, no audio; the track's length is
  looked up in Apple's public music catalogue by its Apple Music id. Shazam's API is unofficial:
  using it is against Shazam's terms of use, and Shazam may slow it down or stop it at any time.
  Turn it off under *Use Shazam* if you prefer.
- **AudD (optional, paid, official API)**, next to Shazam or instead of it. Next to Shazam, AudD
  only gets a sample when Shazam does not know a track or refuses, at most once per 90 seconds.
  With Shazam off, AudD identifies all new music, with an automatic speed calibration for your
  turntable.
- **Local fingerprints.** Every identified track is learned on your own server; the next time it
  is recognized locally, often within 8 seconds, without asking any service.
- **Discogs (optional): your own records.** With a Discogs personal access token, the provider
  reads your collection once a day and shows the names and cover of your pressing. When a track
  ends where the record says, the next track on the side is shown as soon as it starts, without
  waiting for a service. With Shazam on, Shazam hears it once to check it (a skipped track is
  corrected while it plays); with AudD alone, its length on the record confirms it. A track no
  service knows is named from your record when the tracks around it are known (or the side ends
  after it), and learned; a track a service names differently is put on the right record.
- **Its own page in Music Assistant:** what was played and how it was recognized (kept for a
  year), the learned tracks (rename, forget or link one to a track of a record), and your records
  with the tracks learned so far: from Discogs (refresh any time) or added by hand with a typed
  tracklist, so the record context works without Discogs too.
- **Length and position** of the song, also after a needle drop, and track changes on records
  without silence between tracks.
- **Simple settings:** nothing needs to be filled in. Every live input that allows audio analysis
  is recognized; choosing inputs and the other options are advanced.

**Privacy and data:** what is sent to Shazam, Apple, AudD and Discogs, and what is stored on your
server, is listed in the README under *Privacy*.
