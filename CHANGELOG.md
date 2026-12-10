# Changelog

## 0.1.0 (unreleased)

First version of **Vinyl Recognizer**, the successor of *Audio Recognizer: AudD + Local Fingerprints*
(0.13.0). It starts with a new, empty database: your records are learned again as you play them.

**What's new**
- **Shazam, free and on by default.** New music is identified by Shazam, without an account or
  key. Only a Shazam fingerprint of a 12-second sample is sent, no audio; the track's length is
  looked up in Apple's public music catalogue by its Apple Music id. Shazam's API is unofficial:
  using it is against Shazam's terms of use, and Shazam may slow it down or stop it at any time.
  Turn it off under *Use Shazam* if you prefer.
- **AudD is optional.** With Shazam on, an AudD token is a backup: AudD only gets a sample when
  Shazam does not know a track or refuses, at most once per 90 seconds. With Shazam off, AudD works
  as before (including the automatic speed calibration).
- **Discogs (optional): your own records.** With a Discogs personal access token, the provider
  reads your collection once a day and shows the names and cover of your pressing. When a track
  ends where the record says, the next track on the side is shown as soon as it starts, without
  asking any service. If it ends at another length, one sample confirms it.
- **Simpler settings.** The normal page has only *Use Shazam*, the AudD token and the Discogs
  token. Every live input that allows audio analysis is recognized by default; choosing inputs
  (*Only recognize these audio sources*), fast start and the debugging options are advanced. The
  Discogs username, the fixed AudD speed correction, the speed calibration switch, *Forget the
  learned speed* and the minimum gap setting are gone.

**Privacy and data:** what is sent to Shazam, Apple, AudD and Discogs, and what is stored, is
listed in the README under *Privacy*. New compared to the predecessor: Shazam fingerprints (no
audio), Apple length lookups, Discogs collection reads, and a copy of your Discogs collection in
the provider's database (deleted when you remove the token).

**What you need to do:** nothing to start: add the provider and play a record. If you used
*Audio Recognizer*, remove it once Vinyl Recognizer works for you (its database is not taken over).

The history of the earlier provider is in its own repository.
