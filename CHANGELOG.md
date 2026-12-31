# Changelog

## 0.3.0 (unreleased)

**Steadier names, smarter about your records, and three new views on the page.** A rebuilt recognition engine that
double-checks doubtful names, keeps a quiet ending or intro with its song, remembers the order you play a record in,
and runs lighter on small hardware.

- **A doubtful name gets a second look.** With Shazam (the free default), a song that is on none of your records is
  asked about once more before it is learned: one stray answer no longer teaches the provider a wrong name. When the
  answers disagree, the name is shown but not learned for that play. When your record is known and the service names
  a song that is not on the side playing, the predicted track stays until a second answer agrees. A needle drop or
  another record is still recognized: it only takes one more answer. An answer that names a song at a point past its
  length on your record (and past the service's own edit of it) is not taken either: it is asked again. A doubted
  name is still learned when the next song on your record follows it, also without a silence in between. An answer
  that names another song of the side playing waits too when your own fingerprints know that song well but heard
  none of it in this one (a few chance matches do not count): the predicted track stays and the service is asked
  again. And when one song runs into the
  next, a first answer that still hears the last seconds of the song before no longer brings that song back.
- **Quiet endings and intros stay with their song.** An ambient tail or a long fade-out no longer makes a second
  entry on *Played*, and a "hidden track" after a silence on the same track no longer renames the song before it.
  During a long quiet intro, Music Assistant now shows the next track of the record instead of switching back to
  the source's own title.
- **Live and gapless records: Shazam keeps trying.** While a song is still unknown, Shazam is now asked every 30
  seconds for as long as it plays (it slowed down to every 90 seconds after three tries). On a live side, where songs
  run into each other, a later sample often names a song the first ones missed. Every sample now goes at your
  turntable's own speed: Shazam matches across small speed differences, and the retries 1 % slower and faster that
  AudD needs only cost requests there. The advanced setting *Ask more often* is now for AudD alone.
  And a song whose length nobody knows (no length from the service, none on your record) no longer keeps its name
  through the next songs of a live side: Shazam is asked every 30 seconds whether it still plays, and when it names
  the same next song twice, that song takes over from where it began.
- **Your record, filed under another artist, is found.** A song on a record of yours that Discogs files under
  another artist (a song by a guest act, an orchestra on its leader's best-of) was not found until that record's
  tracklist was read. Now, after two such songs in a row, the record guess finds your copy, reads its tracklist and
  uses it as your record.
- **A guessed record shows the album, not a box set.** Many box sets and collections hold an album in the same order,
  so the guess card on *Played* used to list them all (eight records for *L.A. Woman*). It now shows the likeliest
  record, with the others folded away below it, and your plays are kept under that record, so it reaches *Probable
  records*, including the tracks that played before the record was found. When the guess finds nothing after a record change, it searches again with the newest titles only, so
  the new record is found one track sooner.
- **Fewer wrong names on long and live records.** When a catalogue length turns out to be another edit's, Shazam
  keeps being asked whether the song still plays, so the next song takes over in time; when that answer names the
  next track of your record, one answer is enough (it took two, about a minute later). The same title under another
  credit (a duet, a karaoke edit) counts as the same song. While every guessed record expects the same next track, one
  stray answer against it waits for a second. A song that starts in the quiet before the music gets its real start.
- **A song twice on one record, and other word breaks.** A song that a record holds twice (a reprise, the same
  instrumental opening and closing a soundtrack) is placed by the order you play the record in, or as the first
  track of a side when the side just started: it used to show its first place and stay off the record on *Played*.
  And a title with words joined or split ("Wipe Out" from the service, "Wipeout" on your record) is the same song.
- **Two records by one artist.** A song found on one of your records now also reads that artist's other records
  that were not read yet, so a song on two of them is placed by the order you play: Operator from *The Definitive
  Croce* used to land on *Time In A Bottle*, and the next tracks were predicted from the wrong record until a song
  on no *Time In A Bottle* side came by. Each tracklist is still read once, just in time.
- **A band named after its leader.** Shazam's "Nat King Cole" now finds "The Nat King Cole Trio" on your record,
  and "Love Unlimited Orchestra" finds "Love Unlimited": a needle dropped in the middle of such a side used to put
  the track on no record of yours (or on a guessed record you do not have). "... And His Orchestra" no longer counts
  as an act of its own, so two different bandleaders' orchestras are not taken for one act.
- **Your play history helps without Discogs.** When no record is found for the tracks playing, the order you played
  those tracks in before predicts the next one, just like a record's tracklist. It uses your own play history only:
  nothing is sent.
- **New on the page:**
  - *Played* for today or the last 7 or 30 days, with the number of plays in that period.
  - *Link* on *Played* now moves only that one play to the record track you choose (a song on two of your records,
    played from the other one). To change a learned track itself, also for next time, use *Link* on *Learned tracks*.
  - *Learned tracks* grouped by record, folded, so a large library stays easy to browse (or switch to all tracks).
  - *Probable records*: records the provider guessed for tracks you played that are on none of your records. Save
    one as your own record, add your pressing to Discogs, or dismiss it with *Not mine*. The tab only appears when
    there is something to show, and a guessed record whose songs all turn out to be on one of your records (found
    later) is no longer offered. Plays of your own Discogs records never show up there, also not after you remove
    your Discogs token.
  - An opened record (*My records*, and *Learned tracks* by record) is laid out like the record: a card per disc,
    with its sides next to each other, each under a round label with its letter and the side's playing time. On a set
    of more than one disc each card says which disc it is (counted from the side letters, two sides per disc).
    *Played* keeps the short position (A1).
  - Covers load faster: the page asks Apple Music and the Cover Art Archive for small images, the size it shows them
    at (about 7 KB instead of 160 KB from Apple). Music Assistant still gets the large cover.
  - In a recent Music Assistant the page opens inside the Music Assistant app (also over Remote Access). *Learned
    tracks* and *My records* now load in parts, so a large library or collection works there too.
- **Needle moves are seen sooner.** Lifting the needle and putting it down elsewhere often leaves a silence of just
  2 to 3 seconds. Those were easy to miss, so the old title could stay up for the rest of the new song. Now such a
  short silence starts a new song, and a play you cut short no longer makes your play history think the record went
  on. A weak match from your own fingerprints that disagrees with the record playing now waits for Shazam's answer
  first.
- **A player switch mid-song stays one play.** Switching the output player restarts Music Assistant's audio analysis
  in the middle of a song. The song now carries on as one entry on *Played*, and the record in context carries over
  to the new session (if it started again within 10 minutes).
- **Lighter on small hardware.** Looking up a song that is on none of your records no longer goes through a large
  Discogs collection one track at a time: with 15,000 tracks that took about 0.3 s on a fast computer and seconds on
  an HA Green, now about a millisecond. Comparing names against a record's tracklist moved off Music Assistant's
  event loop. The full memory clean-up, which stops all of Music Assistant for a moment (about 0.3 s on an HA Blue,
  up to 1 s on an HA Green), now runs only when Python itself would: once memory has grown by a quarter, and then
  only in a silence of at least 30 seconds or after a side has really ended (it waited 12 seconds without a record:
  long enough for a needle move or a record change to bring the music back during it). Memory hardly grows while
  records play, so during a listening session it practically no longer runs; when the analysis ends, Python's own
  clean-up takes over again. With debug logging on, the provider no longer counts every object in memory after that
  clean-up just for a log line (another 0.2 s pause on an HA Green).
  Music Assistant itself now keeps the objects of its start out of the full clean-up (since mid-December): the
  provider no longer undoes that when the analysis ends, and when Music Assistant reloads one of its providers
  during a record (which hands those objects back), the provider puts them aside again at once (that cost a
  0.5 s pause on an HA Blue, about 1.4 s on an HA Green).
  The collection's index is now built when the provider loads (not at the first track on none of your records, in
  the middle of a song), and a Discogs re-read that changes nothing keeps it. Thanks to @rywill1322 for tracking
  these pauses down in the logs (#5).
- **Two inputs at once.** When two inputs played the same record and both named a new song in the same moment, one
  of them stopped with an error and named it only 30 seconds later. Both now name it at once.
- **Clearer stall lines in the debug log.** Every piece of the provider's work in the background is named in the
  *Event loop stalled* lines, and when nothing named explains a stall but the provider's code is busy in another
  thread, the line says where (`nothing labelled, but our code runs in …`) instead of *nothing of ours*.
- **Hardware guide:** a Raspberry Pi (or another computer) with a sound card can be your turntable's line-in, with
  sendspin-cli as a Sendspin source. See [Hardware](docs/hardware.md).
- Under the hood the recognition engine is organized per question (where a song starts and ends, which song, its
  timing, the record, what is shown, what is learned, what is asked). Nothing to set up.
- **What is sent and stored.** With Shazam: an unknown song is sampled every 30 seconds while it plays (was every
  90 seconds after three tries; in our tests about 5 % more Shazam requests overall); one more request for a newly named song that no record backs (two when
  the answers disagree), and one more when an answer contradicts your record (with AudD only the latter, AudD calls
  stay spared). A new session that starts within 20 s of the previous one counts as after a short silence, so a song
  start the service reports far before it is checked once more (one request). A song that is recognized while it
  already plays longer than its known length is checked until the service confirms it still plays (usually one
  request; it may be another edit, or the wrong name). A song with no known length at all is checked every 30 seconds
  from 90 seconds in, while it plays (with Shazam only; a few requests per song). When a record guess finds a record that is in your collection but not read yet, its
  tracklist is read (at most two copies; no extra search). When a song is found on one of your records, your other
  records by that artist whose tracklist was not read yet are read too (at most 5; each tracklist still only once).
  When a record guess finds nothing for all the titles heard, the newest titles are searched again (with Discogs: one
  more search and its records; with MusicBrainz: no new request). Opening *Probable records* reads those
  records from Discogs (at most 10 at a time, like *Played*); saving an older guess reads it again from Discogs or
  MusicBrainz. Stored: for a play on a guessed record, that record's web page and artist (in the play's details).
  Each play also stores whether it was cut short (in the play's details). The log has a few new lines (an answer
  held or asked again, the record of the previous session in context). An answer your own fingerprints contradict
  costs one more request; one check that names the record's next track saves one: in our tests about 1 % fewer
  Shazam requests overall.

## 0.2.6 (2026-12-25)

**Far fewer requests to Discogs.** After you connected Discogs, Vinyl Recognizer read the tracklist of every record in
your collection, one by one: hundreds of requests for a large collection, mostly for records you may not play for
months. Now it reads only the list of your records, and a record's tracklist at the moment it is needed. This also
follows the Music Assistant community catalog's rule that a provider must not go through your whole library.

- A tracklist is read when a recognized song is on none of the tracklists read so far (your records by that artist,
  newest first, then your compilations; at most 5 per song), when you open the record on the page or link a track to
  it, when *Played* shows a play of it, and after *Add to Discogs…*. A record you also entered yourself is still read with the list, to merge the two.
- Nothing to do: tracklists that were read before are kept, and your records are recognized as before. The first time
  you play an artist, the record's name can appear a few seconds later.
- One difference: a record filed under another artist than the song that plays (a song by Love Unlimited
  Orchestra on a record filed under Barry White; a guest act on someone else's album; a cover) is not found until its tracklist was read. Until then
  its next tracks are not shown ahead. Opening the record once under *My records* solves it. This concerns new
  installations and newly added records only.
- *My records* shows "tracklist read when it plays or when you open it" for a record not read yet, and the message
  after *Refresh from Discogs* no longer counts tracklists.
- What is sent: fewer requests, but their timing now shows Discogs which artists you play (not which songs). Nothing
  else changes in what is sent or stored.
- After *Connect Discogs* inside the Music Assistant app, the page no longer asks you to close a tab that is not
  there: it says to open Vinyl Recognizer again from the menu.

## 0.2.5 (2026-12-24)

**No more dropouts at track changes on lighter hardware.** To keep Python's memory clean-up out of the music, Vinyl
Recognizer ran a full clean-up in every silence between tracks. On a Home Assistant Blue that takes about 0.3 s, but
on a Home Assistant Green it took close to a second: longer than the players' buffer. When the next track started
within a few seconds, you heard a short dropout right at its start. Now a short pause gets only a light clean-up of
what is new (a few milliseconds), and the full clean-up waits for a long silence, when the record has ended. Thanks
to rywill1322 for the report and the measurements (#5).

- Nothing to set up. It helps every installation; slower hardware notices it most.
- A player switch or a network reconnect in the middle of a track no longer starts a full clean-up either.
- Nothing changes in recognition, or in what is sent or stored. The debug log line *Collected garbage in a silence*
  now says whether it was light or full.

## 0.2.4 (2026-12-23)

**Connect Discogs right from the page.** Without a Discogs token, *My records* offers a *Connect Discogs* button. It
was meant to open the provider's settings, but on a new installation it did nothing: Music Assistant shows the
provider's page in a protected tab, and the settings could not open from there. The button now opens a small window
on the page itself: a link to Discogs to make a personal access token, and a field to paste it. The token is checked
with Discogs and saved in the provider's settings, as if you had entered it there.

- After connecting, Music Assistant restarts the provider (as when you change a setting), which then reads your
  collection. The page stops working at that moment: open it again from the Music Assistant menu.
- Only users who may change the provider's settings see the button.
- What is sent: connecting asks Discogs once whose token it is (the same request the provider makes when it starts).
  The token is stored where it always was, encrypted in Music Assistant's settings, and never logged.
- Nothing changes in recognition.

## 0.2.3 (2026-12-22)

**No more stutter warning when Music Assistant starts.** Music Assistant's newest versions watch for providers that
hold up its event loop, which can make playback stutter, and log a warning asking you to report it. Vinyl Recognizer
triggered it once at every start: loading its code (the audio libraries and the recognition engine) took about 0.4 s
on the event loop. The code is now loaded in the background, the way Music Assistant loads providers itself, so the
warning is gone.

- Nothing to set up, and nothing changes in recognition. It only happened while the provider started, usually before
  anything played.
- Nothing changes in what is sent, stored or logged.

## 0.2.2 (2026-12-21)

**Quiet turntables work from the first record.** With automatic silence detection the provider learns the noise level
between tracks of each source, but until it had heard enough gaps (about one record side) it used thresholds made for
a louder source. On a source with a low input level (music around -40 dBFS) much of the music was taken for silence:
the page said *Silence* while a record played, and tracks were not recognized. Now, until the noise level is learned,
the thresholds follow the level of the music itself (25 dB below its median over the last 10 minutes), so a quiet
source works from the first record on. Thanks to Silther for the report (#1).

- Nothing to set up. A source at a normal level works exactly as before, and so does every source once its noise
  level is learned. A source that sits idle before the needle goes down still counts as silence.
- A new log line shows when this applies: `Noise floor not learned yet and the music is quiet: …`.
- Nothing changes in what is sent, stored or logged otherwise.

## 0.2.1 (2026-12-20)

**24-bit line-ins are recognized.** Since Music Assistant 2.11 a line-in that plays on a player outside Sendspin
reaches the provider in the format the source sends, often 24-bit (the default of a Sendspin source). Such a source
got no recognition at all (the log said `unsupported PCM … 24-bit`); now it works like any other, also at 96 kHz.
Playing on Sendspin players was not affected: Music Assistant hands the provider 32-bit audio there.

- Nothing to set up: after the update, the next record you play is recognized.
- At 96 kHz the sample sent to the recognition service is reduced to 48 kHz, so it is no bigger than before.
  Nothing else changes in what is sent, stored or logged.

## 0.2.0 (2026-12-20)

**Just put a record on. It does the rest.** This release teaches the provider to work out *which record* is
spinning, also one you never told it about, and to keep your *Played* page tidy. Discogs and saving your records make
it even better, but nothing has to be set up.

- **It guesses the record, with or without Discogs.** Two recognized tracks in a row are enough: the provider looks up
  records that have them one after the other (on Discogs with your token, otherwise free on MusicBrainz) and from then
  on shows each next track the moment it starts, with the album and cover once one record is left. A guessed track is
  always confirmed by a recognition before it is learned. In a test on 182 real listening sequences, two tracks found
  the right album in about 7 of 10 cases with Discogs and 5 of 10 with MusicBrainz.
- **Keep the record in one click.** While a record is guessed, *Played* shows it at the top. *This is it* confirms it,
  *Save as my record* keeps it under *My records* with its tracklist, and with a Discogs token *Add to Discogs…* lists
  its vinyl pressings: pick yours and it is added to your collection. Tracks already played move to it. Close the card
  with ✕ if you like; the guess goes on.
- **Add a record without typing it.** *My records* → *Add a record* → *Fill in*: the tracklist, lengths, year and
  cover come from MusicBrainz (pick your edition, or type the barcode from the sleeve), or from a Discogs address of
  your pressing. Also when you *Edit* a saved record, e.g. to give it a cover. An edition without a cover scan gets the
  album's cover.
- **Track lengths on *My records*:** the record's own, else the one measured on your turntable (≈), else the
  service's (?).
- **One song, one play.** A song with a quiet moment or a quiet intro, or one that plays on past the length the
  service gave, is now one entry on *Played* instead of two or three. Playing it again from the start is still a new
  play.
- **Better names on your records.** A title with another subtitle ("Going Home: Theme Of The Local Hero") still finds
  your record's track, artists credited with commas ("Bing Crosby, David Bowie") match, and a track is learned under
  your record's name rather than the service's ("Another Love (Instrumental Version)").
- **Fixed:** a track that ran into the next without a pause was missing from *Played*. *Forget play* now also
  removes the play from *Played*, including one that taught nothing (a wrong name for a few seconds of applause).
- *Link* has a search field: type part of the artist or title and pick a suggestion.

**Privacy:** to guess a record, the **titles** of tracks that are on none of your records go to the Discogs search
(the **artist** too, only when the titles alone find nothing), or without a token **artist and title** go to
MusicBrainz, through Music Assistant's own MusicBrainz connection. Never audio; at most one search a minute and 12 an
hour. *Fill in* sends what you typed or pasted, only when you press it. *Add to Discogs* is the only write to your
Discogs account, only on the button. Turn guessing off with the advanced setting *Guess records that are not in your
collection*.

## 0.1.2 (2026-12-14)

- **Track lengths from Shazam work again.** The length of a track Shazam named was looked up in
  the wrong Apple Music store and usually came back empty. Without a length the provider cannot
  tell where a gapless track ends, and every later play of the track spent up to two Shazam
  requests trying to learn it. Now the right store is asked, and a track learned without a length
  gets it from Apple's catalogue the next time it plays, without asking Shazam.
- **Nothing is missed while Shazam makes us wait.** Shazam sometimes turns requests away for a
  while, and the provider then retries for up to about 80 seconds. During that wait it stopped
  listening, so that part of a new track was never learned and the next play of it could need
  Shazam again. Now it keeps fingerprinting and learning meanwhile, and a track it knows is still
  recognized locally during the wait.
- **A doubtful name is no longer learned before it is checked.** When the recognition service
  names a track at a position that makes no sense (it matched a long mix someone uploaded, for
  example), the name is checked once more. If that check got no answer, the name was learned
  anyway, and every later play showed it. Now the provider asks again later (up to 3 times in
  all) and learns the track only once the name is confirmed or corrected. This can cost up to two
  extra requests for such a track.
- **The next track corrects a wrong name before it** (with Discogs or your own records). When the
  service names a track after something else (an uploaded mix, a similar song) and that name is on
  none of your records and was already in doubt, the next track on the record shows what it really
  was: the history and what is learned get the record's name. A first track of a side that no
  service knew is now learned too, once the second track is recognized.
- **A record added on Discogs today is used today.** The collection was read once a day, so a
  record you had just added gave no record names or next-track predictions until the next day
  (unless you pressed *Refresh from Discogs*). Now, when a recognized track is on none of your
  records, the collection is read again in the background (at most once every 10 minutes), and
  the next track uses the new record. This sends a few small extra requests to Discogs while you
  play records that are not in your collection.
- **The search field stays in view.** On *Learned tracks* and *My records* the search field (and
  the record filter) no longer scrolls away with the list.

## 0.1.1 (2026-12-13)

Better use of your records (Discogs or added by hand). Nothing changes in what is sent, stored
or logged; nothing to do after updating.

- **Titles spelled differently find your record.** A service and Discogs often spell a title a
  little differently: "Walkin'" and "Walking", "Romeo & Juliet" and "Romeo and Juliet", "Joe
  Turner's Blues" and "Joe Turner Blues", a slash with or without spaces, or one typo. Such a
  track was not matched to your record, so its names and cover were not shown and the next track
  was not predicted. Now it counts as the same title when the artist is the same. The *Learned
  tracks* and *My records* pages use the same rule, so these tracks no longer show as not learned.
- **A track on two of your records gets the right one.** A song on a best-of and on an album, for
  example, was placed on the record it was linked to before, even while the other record played.
  Now the order you play decides: after the next track the record is known, and the earlier
  tracks are corrected. Until then the record you are most likely playing is shown: the one where
  the track opens a side when you just put a side on, else the one you played most.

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
