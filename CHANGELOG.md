# Changelog

## 0.2.0 (unreleased)

- **The record that plays is guessed, also without Discogs.** Playing a record that is not in your Discogs collection
  or among your own records (or using no Discogs at all)? After two recognized tracks in a row, the provider looks up
  records with those tracks one after the other on a side: on Discogs with your token, otherwise on MusicBrainz (free,
  no account). While these candidates agree, the next track is shown the moment it starts, as with your own records;
  the album and cover appear once one candidate is left (or for the most common one). A guessed track is always
  confirmed by a recognition before it is learned, and after three tracks on the only candidate left the guess is
  trusted. In a test on 182 real listening sequences, two tracks found the right album in about 7 of 10 cases with
  Discogs and 5 of 10 with MusicBrainz.
  **Privacy:** for tracks that are on none of your records, the **titles** go to the Discogs search (the **artist**
  too, in a second request, only when the titles alone find no record with them in a row), or without a token
  **artist and title** go to MusicBrainz; never audio. At most one search a minute and 12 an hour,
  plus reading the tracklists of the best few records. Nothing is added to your collection. Turn it off with the
  advanced setting *Guess records that are not in your collection*. MusicBrainz is asked through Music Assistant's
  own MusicBrainz connection (its mirror and cache, so it is quick); only when that is not available, musicbrainz.org
  directly.
- **Keep a guessed record.** While a record is being guessed, the *Played* page shows it at the top ("Probably this
  one", or "One of these records" with the next track each expects). *This is it* tells the provider which one plays.
  *Save as my record* keeps it under *My records* with its tracklist, so it is known next time. With your Discogs token,
  *Add to Discogs…* lists its vinyl pressings: pick yours and it is added to your Discogs collection (the
  "Uncategorized" folder). Tracks already played move to the saved or added record. The card stays until another
  record plays (people don't watch the page all the time); close it with ✕ if you like (the guess goes on). **This is the only time the
  provider writes to your Discogs account, and only when you press the button.**
- **Track lengths on *My records*.** Each track of a record now shows its length: the record's own (from Discogs or
  as you entered it), else the length measured on your turntable (marked ≈), else the recognition service's (marked ?,
  it can be another edit of the song). Hover a mark to see where a length comes from.
- **Add a record without typing its tracklist.** On *My records* → *Add a record*, type the artist and album title
  and press *Fill in*: the tracklist with lengths, the year and the cover come from MusicBrainz (free, no account),
  vinyl editions first; when there are more editions, pick yours from the list (year, country, format, label and
  catalogue number). Or type the **barcode** from the sleeve, paste a MusicBrainz address, or (with your Discogs
  token) a Discogs address of the exact pressing. Check it and save. This sends one or two requests with what you
  typed or pasted, only when you press the button or pick an edition. A vinyl edition without a cover scan of its
  own gets the album's cover (for a guessed record too). *Fill in* also works when you *Edit* a record you saved
  earlier, e.g. to give it a cover.
- **A song with a quiet moment is one play.** A quiet passage inside a song (or a quiet intro followed by one) used
  to split it into two or three entries on the *Played* page, each starting at the beginning of the song. When the
  music comes back within 20 seconds, at the spot the first part implies (named by the service or recognized
  locally), it now counts as the same play: one entry that grows, and *Forget* removes all its parts. The same goes
  for a song that plays on past the length the service gave (another edit): one entry, not two. Playing the song again from the start is still a new play.
- **A title with another subtitle still finds your record's track.** Shazam's "Going Home: Theme Of The Local Hero"
  is Discogs' "Going Home (Theme From The Local Hero)": by the same act, with lengths that agree within 15 seconds, a
  title that differs only after ":", "(", "[" or " - " now counts as the same track, so it gets its place on the record.
- **Artists credited with commas.** Discogs' "Bing Crosby, David Bowie" and Shazam's "Bing Crosby & David Bowie"
  are now the same act, so such tracks find their record (two duets on a Christmas compilation found none).
- **Learned under your record's name.** When a service adds something to a title that your record does not have
  (Shazam named the piano intro of "Another Love" "Another Love (Instrumental Version)"), the track is now learned as
  the record names it; the service's name still leads to it. If the record's name was learned before, the two become
  one track.
- **Fixed: a track that runs into the next without a pause was missing from *Played*.** When a track ended at its
  known length and the next one followed without silence, the first never appeared in the play history (it was
  recognized and learned, only not listed). It is listed now.
- ***Forget play* removes the play from *Played*.** Until now it only forgot what the play taught, and a play that
  taught nothing (e.g. a service's wrong name for a few seconds of applause) could not be removed at all.
- **Find the record when linking a track.** *Link* now has a search field instead of a long list: type any part of
  the artist or title ("vile", "philad") and pick from the suggestions with the mouse or the arrow keys and Enter.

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
