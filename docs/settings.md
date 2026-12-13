# Settings

Only the first three settings are on the normal page; everything else is under **advanced**, and
the defaults are meant to be left alone. Nothing needs to be filled in: with the defaults Shazam
identifies new music for free.

| Setting | Meaning |
|---|---|
| **Use Shazam (unofficial, free)** | On by default. Identifies music the provider has not learned yet, for free and without an account. Only a Shazam fingerprint of a 12-second sample is sent (no audio); the track's length is looked up in Apple's public music catalogue. It uses Shazam's **unofficial API**, which is against Shazam's terms of use: Shazam may slow it down or stop it at any time. Shazam sometimes turns requests away for a while; then a new track takes longer to be named (tracks already learned are recognized locally as always). |
| **AudD API token (optional)** | AudD is a paid service (free trial) with an official API. Use it next to Shazam or instead of it. With Shazam on, AudD only gets a sample when Shazam does not know a track or refuses (at most one request per 90 seconds): every request is answered, so new tracks are named sooner. With Shazam off, AudD identifies new music on its own. |
| **Discogs personal access token (optional)** | Optional. Reads your record collection on Discogs (once a day, and again when a track is on none of your records), so the provider shows your records' names and covers and knows which track comes next. |
| *Advanced:* **Only recognize these audio sources** | Empty by default: every live source that allows analysis is recognized. Whether a source allows it is set in the source's own settings (*Allow analysis of the audio input*, on by default; turn it off for an input that should not be listened to, such as a microphone). Choose sources here to recognize only those, e.g. only your turntable. Note: with the default, any live input with music (a TV line-in, a VBAN stream) is recognized too, and with AudD that uses requests. |
| *Advanced:* **Learned speed for AudD** (with Shazam off) | Read-only: the speed learned per source, e.g. *Sendspin: Lenco -1.45 %*; *(?)* = found once, not confirmed yet. AudD needs the sample within about 1 % of the speed of the recording it knows: the first time AudD misses a track, the same sample is tried at other speeds (a one-off of usually ~10, at most ~25 requests per source); later identifications refine the speed. |
| *Advanced:* **Check the learned speed again** | A button, for a new turntable, cartridge or speed adjustment: the next track recognized locally is sent to AudD once at the learned speed; if AudD no longer names it, the speed is searched again on that track and the learned speed moves part of the way towards the result (like an identification), so one odd sample cannot throw it away. Happens by itself after 3 tracks in a row AudD did not identify. |
| *Advanced:* **Ask the recognition service more often** | Applies to Shazam and AudD. Off by default. While music is still unidentified, ask every 30 s instead of slowing down to every 90 s. Helps on live and gapless records, at more requests. |
| *Advanced:* **Faster recognition at the start of known tracks** | On by default. Stores more fingerprints of the first 30 seconds of every track, so a replay is often recognized within 4–8 s without asking a service. Uses ~25 % more disk space: turn it off for a very large collection on a small disk. |
| *Advanced:* **Automatic silence detection** | On by default. Learns each source's noise level in the quiet gaps between tracks (about one record side) and puts the thresholds just above it: audio up to 4 dB above it counts as silence, 14 dB above it the music has started again. Until then the defaults below apply. Off: the fixed thresholds below are used. |
| *Advanced:* **Learned noise level between tracks** | Read-only, shown while automatic silence detection is on, per source, e.g. *Sendspin: Lenco -48.6 dBFS (silence below -44.6)*. |
| *Advanced:* **Silence threshold (dBFS)** | Only while automatic silence detection is off. Audio at or below this level counts towards a track gap (default −45). |
| *Advanced:* **Resume threshold (dBFS)** | Only while automatic silence detection is off. Audio at or above this level ends a gap (default −35). |
| *Advanced:* **Save recognition samples for debugging** | Off by default. Keeps the last 250 samples taken for Shazam or AudD (WAV, plus their outcome and level/clipping/left-right measurements) in the provider's data folder, for troubleshooting. They stay on your server. |
| *Advanced:* **Record the input stream for debugging** | Off by default. Temporarily records the live input exactly as the recognizer receives it (WAV, ~10 MB per minute), plus the recognizer's log of each session and a copy of the fingerprint database at its start (about the size of the database; one more copy is kept between sessions), in the provider's data folder, up to the maximum below; then it stops. For troubleshooting recognition only: every recording is deleted automatically 3 days after it started (meanwhile it is included in Home Assistant backups). |
| *Advanced:* **Maximum recording (minutes)** | Shown while recording is on. Total length of all recordings kept (default 60, up to 240 = 4 hours; ~10 MB per minute). |

A silence of at least 2 seconds counts as a track change. Automatic silence detection adapts
the levels to your turntable. With it off, only change the thresholds if track changes are
missed (raise the silence threshold) or detected inside quiet passages (lower it).

[Back to the README](../README.md)
