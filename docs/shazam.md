# Shazam

Shazam identifies music the provider has not learned yet. It is **on by default** (*Use Shazam
(optional, free, unofficial)*), free, and needs no account or key.

## Unofficial

Shazam has no public API for this. The provider talks to Shazam the way the Shazam apps do,
through its **unofficial API**. **That is against Shazam's terms of use.** Shazam may slow it down
or stop it at any time, without notice, and nobody can promise it keeps working. If that is not
acceptable to you, turn off *Use Shazam*: then [AudD](audd.md) (paid, with an official API)
identifies new music, or, without an AudD token, the provider only recognizes what it has
already learned.

This project is not affiliated with Shazam or Apple. Shazam is a trademark of Apple Inc.

## What is sent

- For a track that isn't recognized locally, the provider takes a 12-second sample and computes a
  **Shazam fingerprint** of it on your server (with
  [shazamio-core](https://github.com/shazamio/shazamio-core), the library the *Shazam Now
  Playing* provider uses as well). **Only that fingerprint is sent, no audio.**
- Shazam answers with the title, artist, album, cover and the position in the song. It also gives
  an Apple Music id; the provider then asks **Apple's public music catalogue**
  (`itunes.apple.com`) for the track's length: only that id, once per recording. A learned track
  that has no length yet gets it the same way when it plays again, without a Shazam request.
- Nothing about you or your account is sent; no Shazam account is used.

## How often

- An unknown track is first sampled after 12 seconds (Shazam knows the start of most tracks),
  then every 30 seconds while it stays unknown, at most 40 times in a row: on live and gapless records,
  where tracks run into each other, a later sample often names a track the first ones missed. Every sample
  goes at your turntable's own speed (Shazam matches across small speed differences). When the provider is
  already close to recognizing a track locally, it waits a little before asking. Usually the first sample is enough. Sampling stops as soon as the track is named.
- A track you've played before is recognized locally and costs **no request**, apart from one
  sample, once, when its position in the song isn't known yet (its length comes from Apple's
  catalogue).
- When Shazam's position in a song looks implausible (for example a long mix someone uploaded),
  the title is checked once more; if that check gets no answer, up to 3 times in all. Until it
  is answered the track is shown but not learned.
- With Discogs, a track shown from your collection is not sent, unless it ends at another length
  than the record says (one sample to confirm it).

## When Shazam refuses

Shazam limits how often one internet address may ask, and sometimes turns requests away for a
while (in our tests: periods of up to an hour, mostly in the morning). The provider then waits and
tries the same request again a few times (after 5, 10, 15, 20 and 30 seconds) before giving up
on that sample. Meanwhile:

- tracks you've played before are recognized locally as always;
- a new track is named later, or not at all on that play;
- with an **AudD token** as well, AudD answers when Shazam does not know a track or refuses (at
  most one request per 90 seconds), so new tracks are still named.

Other software on the same network that uses Shazam (for example *Shazam Now Playing*) shares the
same limit.

## How good is it

In a test with 72 samples of real vinyl (December 2026), Shazam named 37 of 40 samples of known
tracks correctly, missed 1, and in the other 2 was right where our earlier label was wrong. In a
second test with samples from the very start of 20 tracks (the first 12 seconds, and 6 to 18
seconds), Shazam named all 40, so a new track can be named after about 12 seconds.

[Back to the README](../README.md)
