# AudD (optional): costs and how many requests to expect

AudD is a commercial recognition service with an official API. It is **optional**: by default
[Shazam](shazam.md) identifies new music for free. An AudD token is useful

- **next to Shazam:** AudD then only gets a sample when Shazam does not know a track or
  refuses, at most one request per 90 seconds. Every request is answered, so new tracks are named
  sooner when Shazam is turning requests away, and AudD knows some recordings Shazam doesn't;
- **instead of Shazam** (turn off *Use Shazam*), if you prefer an official, paid API.

Prices:
- **Free trial:** 300 requests within 14 days, no credit card required.
- After that a **paid plan** is needed. At the time of writing the smallest plan
  (*Indie*) is **$5/month for 1,000 requests**, plus $5 per extra 1,000. Check
  [audd.io/pricing](https://audd.io/pricing/) for current prices.

**Next to Shazam**, expect few requests: only for tracks Shazam misses, or while Shazam refuses.

**With Shazam off**, AudD does all the identifying. How many requests to expect:
- **Speed calibration, once per source** (automatic, only with Shazam off): the first time AudD misses a
  track, the same sample is sent at up to 20 other speeds, plus a few to measure the range that
  works: usually about 10, at most about 25 requests, once (on a real turntable ~1.5 % fast: 10). A record AudD doesn't know at any speed stops the
  calibration after two tries for a day.
- **Checking the learned speed:** after 3 tracks in a row AudD did not identify (an obscure
  record, or a changed speed), the next track recognized locally gets 1 request at the learned
  speed; only if AudD no longer names it, a search for that song follows (usually about 10). The
  button *Check the learned speed again* does the same at once.
- **A track you've played before** usually costs **0 requests**: it is recognized locally.
  Occasionally 1, when local recognition takes longer than ~24 seconds.
- **An unknown track** usually costs **1 to 3 requests**: AudD often doesn't recognize the
  first sample of a track and needs another try.
- **A track AudD can't identify** keeps being tried while it plays, but sparingly: the first
  request after ~24 seconds, two more 30 seconds apart, then one every 90 seconds (at most 20
  in a row). A 4-minute track that AudD doesn't know costs about 5 requests. On live and
  gapless records, where tracks run into each other, the advanced setting *Ask AudD more
  often* asks every 30 seconds instead (about 8 requests for such a track).
- **Occasionally one extra request after AudD identified a track:** when AudD's position in the
  song looks implausible (the title is checked once more; if that check gets no answer, up to
  3 times in all, and the track is not learned until it is answered), or says the track you dropped the
  needle into has already ended (AudD is asked at that moment, up to 3 tries, so the next track
  is named; not needed when the provider recognizes the next track locally first). These count within the 20 per track. A known track without a stored length, or
  whose position in the song is not known yet, gets one request, once, to learn it; for the
  position, up to 5 tries when AudD misses (AudD often misses live recordings).
- Requests stop as soon as the track is identified (apart from the checks above). There are never two requests within 30
  seconds of each other. After an AudD or network error the provider pauses (1 minute, doubling
  up to 15 minutes).
- Example: learning 10 LPs (~100 tracks) takes roughly 100–400 requests, depending on how well
  AudD knows them. After that, replaying them is (nearly) free.

Without a token (and with Shazam off) the provider still recognizes everything it has already
learned. It just can't identify or learn new music.

Get a token at [dashboard.audd.io](https://dashboard.audd.io) and enter it in the provider
settings in Music Assistant.

[Back to the README](../README.md)
