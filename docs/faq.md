# Questions

**I bought a new turntable (or cartridge, phono preamp, audio interface). Do I need to start over?**
No. The local fingerprints describe the music, not your equipment, and are designed to tolerate
differences in sound, volume and small speed variations. Local recognition may be a bit slower
at first. If a track isn't recognized locally, it is identified by Shazam (or AudD) again and
re-learned with your new equipment, and older plays are replaced over time automatically. At worst
the switch costs some extra requests, once per track.

**I play a different pressing of the same album.** Same as above: the same recording is usually
recognized; otherwise it is identified by Shazam (or AudD) once and learned. A compilation with another
mastering of the same song can be recognized more slowly (see [Limitations](limitations.md)).

**Shazam is slow, or names nothing for a while.** Shazam limits how often one internet address
may ask and sometimes turns requests away for up to an hour. Learned tracks are still recognized
locally. Other software on your network that uses Shazam shares that limit. With an AudD token as
well, AudD names new tracks meanwhile; see [Shazam](shazam.md).

**Should I use Shazam, AudD or both?** Shazam alone is free and fine for most. Add AudD (paid) if
Shazam's pauses bother you or it misses many of your records. Use AudD alone if you prefer an
official API: Shazam's is unofficial.

**A track was learned under the wrong name.** Open the provider's page (*Vinyl Recognizer* in
Music Assistant's main menu), go to *Learned tracks* and choose *Rename*; or *Forget* it, so the
next play is identified again. If only one play went wrong, forget that play under *Played*: it disappears from the list too.

**Do I need Discogs?** No. It adds your own records' names and covers and shows the next track at
once; see [Discogs](discogs.md). Without Discogs the provider still guesses the record that plays
from two tracks in a row (on MusicBrainz, no account), and you can add a record yourself on the page
(*My records* → *Add a record*: type artist and album and press *Fill in*, or type the tracklist); it
then works the same way.

**A track was put on the wrong record, or on none.** On the page, choose *Link* next to the track
under *Learned tracks* (or next to one play under *Played*) and pick the record and track.

**AudD (with Shazam off) doesn't recognize many of my tracks, even well-known ones.** Usually your turntable's
speed: AudD accepts a sample only within about 1 % of the speed of the recording it knows, while
local recognition does not mind. In our tests (40 samples, each sent at 12 speeds) a turntable
that ran a little fast got 9 of 40 recognized at the original speed and 29 of 40 at 1.5 % slower.

**Automatic speed calibration** finds this by itself: the first time
AudD misses a track, the same sample is tried at other speeds (0.5 % apart, up to ±5 %), the
middle of the range where AudD names the song becomes your speed, and every later
identification refines it. It costs a one-off of usually about 10, at most about 25 extra requests per source. The
log shows `Speed calibration: ...` lines.

**I have a new turntable (or adjusted its speed).** Press *Check the learned speed again* in the
advanced settings, or just play: after 3 tracks in a row AudD did not identify, the provider
checks the learned speed on the next track it recognizes locally (a track AudD knows). If AudD
still names it, the speed is fine and those tracks were simply unknown to AudD; if not, the
speed is searched again on that track, and the learned speed moves part of the way towards what
that search finds, as with an identification. An obscure record or one odd sample
(a quiet intro, for example) therefore never throws the learned speed away; a real speed change
gets there within a few tracks, because every AudD hit moves it further.

If AudD still misses most tracks after calibrating, measure the speed with a phone app, e.g. the
free [Turntable Speed](https://apps.apple.com/app/id1604670976) for iPhone (put the phone on the
platter while it turns), and adjust the turntable's speed if you can (many have a speed trim
screw); this also makes your records sound right. Then press *Check the learned speed again*.
You don't need a perfect speed: AudD knows several uploads of many recordings, 1–2 % apart in
speed, and when AudD misses a track the next tries also go 1 % slower and faster, at no extra
requests.

**Track changes are missed, or a quiet part of a track is taken as a track change.**
*Automatic silence detection* (advanced setting, on by default) learns the noise level between
tracks of each source in about one record side; until then the default thresholds (-45/-35 dBFS)
apply, lowered on a quiet source (they follow the music level, 25 dB below it). The `Analysis started` line in the log shows the thresholds in use, and *Learned noise level
between tracks* in the settings shows what was learned. On a very noisy input (groove noise or hum
not far below the music) a quiet fade-out can still end a track early: a cleaner connection, or a
higher input level, helps. With automatic detection off, set the thresholds yourself (see
[Settings](settings.md)).

[Back to the README](../README.md)
