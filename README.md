# Vinyl Recognizer

*Your records, recognized and remembered.*

**Just put a record on. It does the rest.** Vinyl Recognizer is a Music Assistant audio-analysis provider that
listens to a **live audio source**, such as a turntable on a line-in. It names every track (title, artist, cover,
length, where you are in the song), works out which record is spinning, even one you never told it about, and shows
the next track the moment the needle reaches it. Everything it hears is remembered **on your own server**, so the next
time you play that record it is recognized in seconds, without asking any online service.

Nothing to set up, no account needed. Want it even smoother? Connect your Discogs collection or keep a record with one
click, but you don't have to.

> **A recognition service discovers. Local fingerprints remember. Music Assistant displays.**

> **Status: beta (0.3.0).**
> Developed and tested on many hours of real vinyl on one setup. Feedback is very welcome.
>
> **It requires Music Assistant 2.11 or later.**

## What's new in 0.3

**Steadier names, smarter about your records, three new views on the page.**

- **A doubtful name gets a second look** before it is learned, so one stray answer no longer sticks. A song that
  contradicts the record playing waits for a second answer too.
- **Quiet endings and intros stay with their song:** no extra entry for an ambient tail, and during a long quiet
  intro the next track of the record is shown.
- **Your play history helps without Discogs:** the order you played tracks in before predicts the next one.
- **On the page:** *Played* for today or the last 7 or 30 days; *Learned tracks* grouped by record; and *Probable records*, the
  records you play that are not in your collection yet, ready to save or add to Discogs.
- **Lighter on small hardware**, and a player switch mid-song stays one play.

## What's new in 0.2.6

**Far fewer requests to Discogs.** Connecting your collection used to read the tracklist of every record in it. Now
only the list of your records is read, and a record's tracklist when you play something by its artist or open the
record on the page.

## What's new in 0.2.5

**No more dropouts at track changes on lighter hardware.** On a Home Assistant Green, the memory clean-up Vinyl
Recognizer ran in every pause between tracks could take almost a second and cut into the start of the next track. A
short pause now gets only a light clean-up; the full one waits until the record has ended.

## What's new in 0.2

**Just put a record on. It does the rest.** Discogs and saving your records make it even better, but nothing has to
be set up.

- **It figures out the record, also one that is not in your collection.** Two tracks in, it knows which record is
  spinning (on Discogs, or free on MusicBrainz), shows each next track the moment it starts, and offers to keep the
  record: *Save as my record*, or *Add to Discogs…* with your own pressing.
- **Add a record without typing it:** *Fill in* reads the tracklist from MusicBrainz (pick your edition, or type the
  barcode) or from a Discogs address. *My records* now shows each track's length.
- **Fewer loose ends in *Played*:** a song with a quiet moment or a quiet intro is one play, a track that runs into
  the next without a pause is listed, *Forget play* removes any play, and a title with another subtitle still finds
  its place on your record.

## Why this recognizer

- **Fast, often instant.** A record you have played before is recognized on your own server in
  seconds: half the time within 8 seconds, 9 times out of 10 within 18. With your records known
  (from Discogs, or entered on the provider's page), the next track on the side is shown **the
  moment it starts**: the provider already knows what comes next and checks it while it plays. A
  recognition service is only asked about music it has never heard.
- **Free by default, nothing to fill in.** New music is identified by **Shazam**, without an
  account. **AudD** (paid, official API) can be used next to Shazam or instead of it, and
  **Discogs** (free) as your record shelf; both are optional.
- **It remembers your records.** Every identified track is learned with the provider's own
  fingerprints. Next time it is recognized locally, with no request to any service, also when the
  service is down or refuses.
- **Much better with your Discogs collection (optional, free).** A recognition service knows the
  recording, not your record. With a Discogs token the provider knows what is on your shelf, and
  that makes a real difference:
  - it shows the names, album and cover of **your pressing**, as printed on the record;
  - it knows which track comes next on the side and shows it **as soon as it starts**;
  - it fills in tracks **no service knows** (a record's lesser-known songs, compilations, small
    labels) when the tracks around them are known, and learns them for next time;
  - it puts a track a service names differently (another release, a karaoke or cover credit) on
    the right record.

  Without Discogs everything else works the same. If you keep your records on Discogs, connect it.
- **It figures out the record, even one you never told it about.** Put on any LP: one that is not in your Discogs
  collection, or no Discogs at all. After two tracks it works out which record is spinning (on Discogs, or free on
  MusicBrainz), and from then on it is one step ahead of you:
  - the next track appears **the moment the needle reaches it**;
  - the tracks you already heard **snap into their place** on the record, the first one too;
  - a name a service gets slightly wrong (a live release, an "Instrumental Version", a compilation) still lands on
    the right track;
  - a song with a quiet passage stays one song.

  Even a compilation works: Wham!, Elton John, Cher, Wizzard, four artists whose songs are on countless Christmas
  records. Three songs in, it had pinned down the exact LP (*Now That's What I Call Christmas*, the 12" vinyl), and it
  announced Wizzard before a note of it had been recognized. With Discogs or without: MusicBrainz finds the same record.

  Like the record? Keep it with one click, or add **your pressing** to your Discogs collection right from the page.
  You just play records; the provider does the rest.
- **More than a title.** It knows the track's length and where you are in the song, so Music
  Assistant and players that support it show a progress bar, also after you drop the needle in
  the middle of a track. Records without silence between tracks are handled too.
- **Its own page in Music Assistant:** what you played (and how it was recognized), the tracks
  it has learned (rename or forget one), and with Discogs your records with the tracks learned so
  far. See [The provider's page](#the-providers-page).
- **Lightweight, also on simple hardware.** Developed on a Home Assistant Blue (a 2019 ARM board).
  It adds two Python packages (SciPy and shazamio-core) and nothing else: no add-on, container,
  machine-learning model or database server. Heavy work runs at low priority, outside Music
  Assistant's main loop.
- **Privacy:** no audio goes to Shazam (only a fingerprint), records you've played before are not
  sent anywhere, no telemetry. Details under [Privacy](#privacy).

## How it works

1. You play a record through a live source in Music Assistant (for example the line-in of a
   **Sendspin** device).
2. The provider listens. Silence between tracks marks a track change; on records without
   silence it uses the track's length.
3. A track it has heard before is recognized **locally**, from its own fingerprint database: no
   internet, no cost.
4. An unknown track is identified from a short sample by **Shazam** (or AudD), and learned while
   it plays, so next time it is recognized locally.
5. With **Discogs**, the track is matched to the record in your collection: its names and cover
   are shown, and when the track ends the next one on the side is shown as soon as it starts.
6. Title, artist, album, cover, length and position appear on the player.

**What to expect:** the first time you play a record, usually up to half a minute per track
before the title shows; longer when Shazam is turning requests away for a while (it does that
now and then). After that, tracks are recognized locally, often within 8 seconds and nearly always within 20. More in
[What to expect and tips](docs/what-to-expect.md).

## Requirements

- **Music Assistant 2.11 or later** (until 2.11.0 is out: the 2.11 beta or Nightly).
- A **live audio source that allows audio analysis**, for example the line-in of a *Sendspin*
  device or *VBAN Receiver*. Hardware suggestions (a USB turntable on an ESP32-S3, the Apollo
  CAST PRO-1, a Raspberry Pi with a sound card running sendspin-cli, VBAN from a computer):
  [Hardware](docs/hardware.md).
- Internet access from the Music Assistant server for new music (Shazam, Apple's catalogue for
  track lengths, MusicBrainz to guess records; AudD and Discogs if you use them).
- Optional: an **AudD API token** ([AudD](docs/audd.md)), a **Discogs personal access token**
  ([Discogs](docs/discogs.md)).

## Installation

The provider comes from the Music Assistant **Community Catalog**, which is off on a new
Music Assistant installation:

1. In Music Assistant, open **Settings → Marketplace**.
2. Open the **⋮** menu (top right) and **enable the community catalog** (you need the admin role).
3. Go to the **Audio analysis** tab, find **Vinyl Recognizer** (marked *Community* and *Beta*) and
   choose **Add**.
4. That's it: Shazam is on by default. If your records are on Discogs, enter a **Discogs token**
   (recommended: your own records' names and covers, the next track at once, and tracks no service
   knows), and an **AudD token** (next to Shazam, or turn Shazam off to use
   AudD alone). Every live input that allows
   audio analysis is recognized (*Allow analysis of the audio input* in the input's own settings,
   on by default); to recognize only your turntable, choose it under *Only recognize these audio
   sources* (advanced).
5. Play a record.

Updates of the provider come through the Marketplace as well. Settings: [Settings](docs/settings.md).

## The provider's page

Vinyl Recognizer adds a page to Music Assistant's main menu (*Vinyl Recognizer*; Music Assistant
2.11 from the Nightly of 19 November 2026 or beta 2.11.0b10). It opens in a new tab, with these
lists:

- **Played:** while a record that is not among yours is guessed, it is shown at the top (keep it with *Save as my
  record* or *Add to Discogs…*). Below: every track played on your inputs, with when, which record and side (with Discogs),
  and how it was recognized (locally, Shazam, AudD, or as the next track on the record).
  Stretches of music that were not recognized are listed too. Show *All* (the last year), *Today*, *Last 7 days* or
  *Last 30 days*, with the number of plays in it. *Details* shows more: after how many
  seconds, how many requests, what was learned.
- **Learned tracks:** everything the provider has learned, grouped by record (click a record to unfold it; or show
  all tracks), with how often each was played in the last year and how much space it takes. **Rename** a track that was learned under a wrong name (the old name keeps
  reaching it; if the right name is learned already, the two are merged), or **forget** it: the next play asks a recognition service again. A single play can
  be forgotten from *Played* (it is removed from the list, also one that taught nothing). **Link** a track to a track on one of your records
  when it was not placed on the right one (on *Played*, *Link* moves only that one play); a linked track takes the record's names (and its cover:
  a cover that came with a wrong artist is dropped). Only users who may change provider settings can do this.
- **My records:** your Discogs collection, and per record which tracks have been learned and how long they are
  (the record's lengths, else measured on your turntable). **Refresh
  from Discogs** reads the list of your records now (otherwise once a day). A record's tracklist is read when you play
  something by its artist or open the record here; *Refresh tracklist* re-reads it. Without Discogs (or for a record that is not on it) **add a record** yourself: artist,
  title and its tracklist, one line per track (`A1 Title 3:45`), or type
  artist and album (or the barcode) and press *Fill in* to get the tracklist from MusicBrainz (no account). Your own records are used just like
  Discogs ones and are stored only in the provider's local database.
- **Probable records** (only shown when there are any): records the provider guessed for tracks you played that are
  on none of your records, most played first, with the tracks you heard. *Save as my record*, *Add to Discogs…*
  (with a token, for a record found on Discogs), or *Not mine*: it disappears, and its plays keep the recognition
  service's names.

In a recent Music Assistant (2.12 Nightly from 25 December 2026 on) the page opens inside the Music Assistant app,
also through Home Assistant and over Remote Access. In older versions, opened through Home Assistant, it opens in a
new tab on Music Assistant's address on your home network; if nothing opens there, allow pop-ups for your Home
Assistant address in the browser.

## Shazam: unofficial

The provider talks to Shazam the way the Shazam apps do: through Shazam's **unofficial API**, with
no account or key. **Using it this way is against Shazam's terms of use**, and Shazam may slow it
down or stop it at any time, without notice. If that is not acceptable to you, turn off *Use
Shazam* and use AudD (a paid service with an official API), or only what has been learned. This
project is not affiliated with Shazam or Apple. More: [Shazam](docs/shazam.md).

## Privacy

What is **sent**, and to whom:

- **Shazam** (on by default): for music that isn't recognized locally, a **Shazam fingerprint**
  of a 12-second sample, computed on your server. **No audio is sent.** An unknown track is
  sampled again every 30 seconds while it stays unknown (usually once is enough).
  Shazam's answer includes an Apple Music id; the provider then asks **Apple's public music
  catalogue** (`itunes.apple.com`) for the track's length: only that id, once per recording (also
  later, for a learned track that has no length yet, instead of asking Shazam again).
- **AudD** (only with a token): a 12-second **mono audio sample** with your token. With Shazam on,
  only when Shazam doesn't know a track or refuses (at most once per 90 seconds); with Shazam off,
  for every track that isn't recognized locally, plus the one-off checks below, and a one-off
  speed calibration for your turntable (usually about 10 samples per source): see
  [AudD](docs/audd.md). When AudD's cover comes from Deezer, the provider checks it with one
  request without audio (Deezer sometimes returns an empty image).
- **Discogs** (only with a token): the **list of your records** is read once a day; also when a recognized track
  is on none of your records (a record added today), at most once every 10 minutes. A record's **tracklist** is
  requested only when it is needed: when a recognized song is on none of the tracklists read so far, those of your
  records by its artist, then of your compilations (at most 5 per song); when a song is found on one of your records,
  your other records by that artist whose tracklist was not read yet (at most 5); when you open the record on the page, link a
  track to it, see a play of it in *Played* or add it to Discogs there; or when you also entered that record yourself. So Discogs can tell which of
  your records you may be playing, not which song. Before a record's names and cover are shown, Discogs is asked again if the
  copy is older than 6 hours (Discogs' rule). **Guessing a record**: see the next point.
- **Guessing a record** (on by default, advanced setting *Guess records that are not in your collection*): after two
  recognized tracks in a row that are on none of your records, the record that plays is looked up: with a Discogs
  token their **titles** go to the Discogs search, and only when the titles alone find no record with them in a row
  a second search adds the **artist**; without a token their **artist and title** go to
  [MusicBrainz](https://musicbrainz.org) (no account). Never audio. At most one search a minute and 12 an hour (each
  one or two requests; with Discogs a few more when the oldest titles turn out to be another record's, then the newest
  ones are searched again), plus the tracklists of the best few records; when one of them is in your Discogs collection,
  the tracklist of your copy too (at most two, no extra search). Covers of records found on MusicBrainz come from the Cover Art Archive.
  MusicBrainz is asked through Music Assistant's own MusicBrainz connection (Music Assistant's MusicBrainz mirror,
  with its cache); only when that is not available, musicbrainz.org directly. When no record is found, the order you
  played those tracks in before (your own play history) predicts the next one: nothing is sent for that.
- **Probable records** on the page: opening it reads those records from Discogs again (at most 10 at a time; Discogs'
  6-hour rule), and *Save as my record* of an older guess reads its tracklist again (Discogs or MusicBrainz).
- **Add to Discogs** (with a token): opening it asks Discogs for the album's vinyl pressings (a few requests); the
  pressing you pick is added to your Discogs collection. The only write to your Discogs account, only when you press
  the button.
- **Fill in on the page**: *Add a record* → *Fill in* looks the record up on MusicBrainz (the artist and album
  you typed, a barcode, or a pasted address; as above, through Music Assistant's MusicBrainz) or, for a pasted Discogs
  address and with a token, on Discogs. One or two requests, only when you press it or pick another edition.
- **Record context** (with Discogs): the next track on the side is shown from your collection
  at once. With Shazam on, **one** Shazam fingerprint of it is sent to check it (no audio), so a
  wrong guess is corrected and nothing is learned under a wrong name; with AudD alone, AudD gets a
  sample only when the track ends at another length than the record says. When an answer names a song that is not on
  the side playing, the service is asked once more before it replaces the predicted track.
- **A second look** (Shazam only): a newly named track that none of your records backs is checked with **one** more
  Shazam fingerprint before it is learned (two when the answers disagree). Not with AudD.
- Known tracks are recognized locally and **not sent anywhere**. A known track whose length or
  position in the song isn't stored yet is sampled once to learn it (sent to Shazam, or to AudD
  as above). So is a track that plays on past its known length: the service is asked whether it still plays (usually
  once).
- **No telemetry.** Nothing else is sent.

What is **stored**, only on your Music Assistant server (in the provider's data folder):

- `vinyl_recognizer/fingerprints.sqlite3`: the fingerprints the provider computes of the music
  you play (never uploaded or shared), the names it learned, and with Discogs a copy of your
  collection's releases and the tracklists read so far (deleted when you remove the Discogs token, and records
  you no longer own are removed). When a track shown from your collection could not be confirmed,
  the fingerprints of that one play are kept until it plays again. Records you enter yourself on
  the provider's page, or keep from a guess with *Save as my record*, are stored here too and never sent anywhere
  (one you later add to Discogs is merged into the Discogs copy).
- In the same database, **what you played**: per track or stretch of music, when it played, on
  which input, what was shown and how it was recognized. It is kept for **one year** and shown
  only on the provider's page; *Forget play* removes a play from it, with what that play taught. A play on a guessed
  record also keeps that record's web page (Discogs or MusicBrainz) and artist, for *Probable records*.
- `speed_calibration.json` (AudD only) and `noise_floor.json`: a few numbers per source, no audio.
- Debug options (off by default) keep samples or recordings for troubleshooting; they stay on
  your server and are deleted automatically.

Music Assistant shows the recognized metadata on the player and does not store it in its
library. Your player loads cover images itself, as for any artwork in Music Assistant.

## Disk space

The fingerprint database **grows as you play new music**: about 1.25 MB per 3-minute track (two
plays of each track are kept), so roughly **125 MB for 10 records and 1.25 GB for 100 records**. It
is included in Home Assistant backups, and removing the provider deletes it. Details:
[Disk space](docs/disk-space.md).

## More documentation

- [Hardware: getting your turntable into Music Assistant](docs/hardware.md)
- [What to expect and tips for the best results](docs/what-to-expect.md)
- [Shazam](docs/shazam.md), [AudD](docs/audd.md), [Discogs](docs/discogs.md)
- [Settings](docs/settings.md)
- [Limitations](docs/limitations.md)
- [Questions](docs/faq.md)
- [Troubleshooting and log lines](docs/troubleshooting.md)
- [Disk space](docs/disk-space.md)

Questions, ideas or a setup to share? Join the [Discussions](https://github.com/ChrisMisker/music-assistant-vinyl-recognizer/discussions):
[Q&A](https://github.com/ChrisMisker/music-assistant-vinyl-recognizer/discussions/categories/q-a),
[feature requests](https://github.com/ChrisMisker/music-assistant-vinyl-recognizer/discussions/categories/feature-requests)
and [hardware setups](https://github.com/ChrisMisker/music-assistant-vinyl-recognizer/discussions/categories/hardware-setups).
Something that does not work as documented goes in the
[issues](https://github.com/ChrisMisker/music-assistant-vinyl-recognizer/issues).

## Licence and notices

[Apache License 2.0](LICENSE), the same licence as Music Assistant.

The fingerprint code (`vinyl_recognizer/panako.py`) is adapted from
[audalign](https://github.com/benfmiller/audalign) by Ben Miller (MIT licence) and the
spectrogram of [matplotlib](https://matplotlib.org) (matplotlib licence); both licences are
included in that file. Shazam fingerprints are computed with
[shazamio-core](https://github.com/shazamio/shazamio-core) (MIT licence).

This application uses Discogs' API but is not affiliated with, sponsored or endorsed by Discogs.
'Discogs' is a trademark of Zink Media, LLC. Data provided by [Discogs](https://www.discogs.com/).
Record data without a Discogs token from [MusicBrainz](https://musicbrainz.org/) (CC0), covers from the
[Cover Art Archive](https://coverartarchive.org/).

Shazam is a trademark of Apple Inc. This project is not affiliated with Shazam or Apple.

*Developed by Chris Misker, with the help of [Claude Code](https://claude.com/claude-code).*

## Development

Release history: [CHANGELOG.md](CHANGELOG.md).

Tests run without Music Assistant installed: `uv sync && uv run pytest`. The `scripts/` folder
holds the maintainer's tools (deploy to a test server, fetch logs and recordings, offline replays
and regression runs); configure them with `.deploy.env` (see `.deploy.env.example`).
