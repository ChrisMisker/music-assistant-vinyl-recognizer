# Discogs (optional)

[Discogs](https://www.discogs.com/) is a free database of records, where many collectors keep a
list of the records they own (their *collection*). With a Discogs token the provider uses your
collection to show **your own records**: free, and optional, but if your records are on Discogs it
makes recognition noticeably better.

## What it adds

- **The names and cover of your pressing.** A recognition service identifies the recording, not
  your record, and often names a digital compilation as the album. When a track is matched to a
  record in your collection, the provider shows the artist and title as printed on that record,
  and its album title, year and cover.
- **The next track, at once.** Once a track on a side is known, the provider knows which track
  comes next. When the track ends where the record says it should, the next one is shown as soon as
  it starts. With Shazam on, Shazam hears it once to check (a skipped track or another pressing's
  order is then corrected while it plays); with AudD alone, its length on the record confirms it.
  A track that is recognized locally as something else always wins.
- **Tracks no service knows.** Shazam and AudD don't know every song (a record's lesser-known
  tracks, compilations, small labels). When the track before and the track after it on the record
  are known, the one in between is named from your record and learned, so the next time it is
  recognized locally. The last track of a side is confirmed the same way when the side ends after
  it, and the first track of a side once the second one is known.
- **A wrong name corrected by the next track.** Sometimes a service names a track after something
  else entirely (an uploaded mix that contains it, or a similar song). When that name is on none
  of your records and was already in doubt (its position in the song made no sense and no check
  confirmed it, or it contradicted the track the record predicted), the next track on the record
  shows what it was: it gets the record's name, in the history too, and is learned under it.
- **Other names, the right record.** Services often name another release of a song: a karaoke or
  cover credit, a solo name for a duo, "Live" or "Alternate Version" added to the title. A track
  with the same (or a very similar) title on the record you are playing counts as that record's
  track, also afterwards, once the next track shows which record plays. It is then **learned under the record's name**
  ("Another Love", not the service's "Another Love (Instrumental Version)"); the service's name stays an alias, so it
  still leads to the same track. Across your whole
  collection only the same title counts (small spelling differences such as "Walkin'" and
  "Walking" or "&" and "and" included, for the same artist), and not when the service's artist has
  records of their own there.
- **Lengths of your pressing.** Discogs often lists each track's length on that record, which
  helps to see where a track ends on records without silence between tracks.

Records that are not in your collection are shown with the service's names, as without Discogs.

## Setting it up

1. Log in at [discogs.com](https://www.discogs.com/), open **Settings → Developers** and choose
   **Generate new token**.
2. On the provider's page, *My records* → **Connect Discogs**: paste the token and choose
   **Connect**. The token is checked with Discogs and saved in the provider's settings; Music
   Assistant then restarts the provider, so open its page again from the menu. (Or paste it in
   the provider's settings under *Discogs personal access token (optional)*.)
3. The list of your records is read when the provider starts; a record's tracklist follows when you first play
   something by its artist. Make sure the records you play are in your
   Discogs collection (the exact pressing works best: its tracklist and lengths are used).
4. Added a record on Discogs just now? It is picked up while you play it (from the second track
   on). To use it from the first track, on the provider's page *My records* → **Refresh from
   Discogs** reads the list at once (*Refresh tracklist* re-reads one record's tracklist).

## How it is used

- The **list of your records** is read once a day (one request per 100 records, and one to see whose token it is).
  Records you no longer own are removed from the copy.
- A record's **tracklist** is read when it is needed, never for the whole collection at once: when a recognized song is
  on none of the tracklists read so far, those of your records by its artist are read, newest first, then those of your
  compilations ("Various"); at most 5 per song, about 1.5 seconds apart. When a song is found on one of your records,
  your other records by that artist whose tracklist was not read yet are read too (at most 5, not the compilations), so
  a song on two of them is placed by the order you play. Also when you open the record on the page,
  when *Played* shows a play of it, when you link a track to it or add it with *Add to Discogs…*, and for a record you also entered yourself (to merge the two).
  Once read it is kept. Until then *My records* says "tracklist read when it plays or when you open it".
- A record you added on Discogs today is picked up by itself: when a recognized track is on none
  of your records, the collection is read again (at most once every 10 minutes, so playing a
  record that is not in your collection costs a few small requests an hour). The next track then
  uses it. **Refresh from Discogs** does it at once.
- Before a record's names and cover are shown, Discogs is asked again when the copy is older than
  6 hours, as Discogs' terms require. Learned tracks never keep Discogs' cover: it is always shown
  from the record's current copy (a record you remove from your collection loses it).
- **What is sent to Discogs:** the token reads your own collection. With *Guess records* on (the default), the
  titles of tracks that are on none of your records are searched too (below). Which tracklists are requested shows
  which artists you play, not which songs. Nothing else about what you play. The
  provider writes to your account only when you press *Add to Discogs…* (below).
- The copy lives in the provider's database on your server. Removing the token deletes it
  (records you added yourself stay).
- A track placed on the wrong record (or on none) can be linked by hand on the page: *Link* next
  to it under *Learned tracks*. A linked track is placed on that record from then on. *Link* next to
  a play on *Played* moves only that play (a song on two of your records, played from the other one).
- A track shown from your collection is checked once by Shazam (with Shazam on), else confirmed
  by its length. If it ends at a clearly different length, one sample is sent to Shazam (or AudD);
  when no service can answer, the fingerprints of that play are kept (a few tens of KB) until the
  same record plays again, to compare.

## A record that is not in your collection: the provider guesses it

(Without a Discogs token the same is done with [MusicBrainz](https://musicbrainz.org), see below.)

Playing a record you have not added to Discogs (new, borrowed, a friend's)? After **two recognized tracks in a row**
that are on none of your records, the provider searches Discogs for vinyl records with those titles together (the
titles only: no audio, nothing about you) and reads the tracklists of the best few. Short, common titles can drown in
other records ("Another Love", "I Know"): when none of the records found has the tracks one after the other, one more
search adds the artist. (Not first, because compilations are credited to "Various".) When nothing is found for all
the titles together, the oldest may be another record's (you changed records): then the newest titles alone are
searched again (with MusicBrainz this needs no new request). Every record
that has the two tracks one after the other on one side is kept as a candidate.

When a record the search found is **in your collection** (the same pressing, or one with the same artist and title)
and its tracklist was not read yet, that tracklist is read (at most two of your copies) and the record is used as
your own record: no guess, no card. This finds a record of yours filed under another artist than the songs on it.

- While the candidates agree on what comes next, the **next track is shown as it starts**, like a record from your
  collection. Unlike your own records, a guessed track is always confirmed by a recognition (a local match, or one
  Shazam/AudD check) before it is learned: the length alone is not trusted.
- The album name and cover are shown for the likeliest candidate. Box sets and collections often hold the album in
  the same order, so several records can fit: the likeliest is one not numbered per disc (box sets and multi-disc
  compilations are), then the most common (Discogs users owning it, or MusicBrainz editions), then the one with the
  fewest tracks (an album over a collection). Measured on 15 guesses with several records: the record played came
  first every time. Plays are kept under that record too, so it reaches *Probable records*.
- Each recognized track drops the candidates it does not fit. When it fits none, the last three titles are searched
  again (a compilation that moved on, another record).
- After three tracks in a row on the only candidate left, the guess is trusted like a record of yours.
- Searches: at most one a minute and 12 an hour. A search that finds no record with all of the last titles tries
  the newest ones alone too (a record change): on Discogs one or two more requests, on MusicBrainz none.
  Candidates are kept in memory only, for at most 6 hours, and **nothing is added to your collection.** Each play
  on a guessed record keeps that record's id, web page and artist in your play history (also the tracks that played
  before it was found: up to six, from the last 20 minutes), so you can come back to it under *Probable records*.
- **No record found?** Then the order you played those tracks in before, from your own play history, predicts the
  next track in the same way (shown at once, confirmed by a recognition). Nothing is sent for it.
- Measured on 182 real sequences of played tracks: after two tracks the right next track was predicted in about 7 of
  10 cases; after three, the right record was found in 6 of 10 and a wrong one in less than 1 of 10 (mostly a box set
  that repeats a studio album: the track names were right anyway).
- **On the *Played* page** the guess is shown at the top while it lasts: the likeliest record, its cover, a link to
  it and the next track it expects; the other records that still fit are folded away below it. Buttons:
  - **This is it**: when several fit, tell the provider which one plays (it is then used like your own records).
  - **Save as my record**: keep it under *My records* with its tracklist (and its MusicBrainz cover; never a Discogs
    one). Tracks already played move to it. Stored only on your server.
  - **Add to Discogs…** (with a token, for a record found on Discogs): shows the vinyl pressings of the album; pick
    yours (label, catalogue number and country are on the sleeve) and it is added to your Discogs collection, folder
    "Uncategorized". The collection is then read again and tracks already played move to it. This is the only thing
    the provider ever writes to your Discogs account, and only when you press the button.
- **Probable records** (a tab on the page, shown when there are any): every guessed record you played and did not
  keep yet, with the tracks heard, also after the card on *Played* is gone. The same *Save as my record* and *Add to
  Discogs…*, plus *Not mine*: the record disappears and its plays keep the recognition service's names. Discogs'
  names are shown only from a copy read in the last 6 hours (the tab reads up to 10 records each time it opens),
  else the service's.
- Turn it off with the advanced setting *Guess records that are not in your collection* (also the play-history
  predictions).
- **Without a Discogs token** the records are looked up on MusicBrainz (free, no account): per heard track one search
  with its artist and title, then the tracklists of the best few albums (vinyl editions first). It finds the right
  album less often (5 in 10 after two tracks, against 7 in 10 with Discogs) and may pick a CD edition of it: the order
  of the tracks is what counts. Covers come from the Cover Art Archive. MusicBrainz is asked through Music
  Assistant's own MusicBrainz connection (its mirror and cache, so it is quick); only when that is not available,
  musicbrainz.org directly (one request a second, so a guess can take a few seconds more).

## Without Discogs: add records yourself

On the page, *My records* → **Add a record**: artist, title, optionally year and a cover image
address, and the tracklist, one line per track: position, title and optionally the length, e.g.
`A1 Sudden Stop 2:45`; on a compilation `A2 Paul Williams - I Won't Last A Day Without You 4:30`.
These records are used exactly like Discogs ones (names, the next track, placing tracks), are
stored only in the provider's database, and are never sent anywhere. Edit or delete them on the
same page. A record's cover is shown for all its tracks, also for plays from before you added it;
without one, each track shows the recognition service's cover, if any.

**Fill in** (no typing the tracklist): type the artist and album title and press **Fill in**: the tracklist (with
lengths), year and cover are looked up on [MusicBrainz](https://musicbrainz.org) (free, no account), vinyl editions
first. When MusicBrainz knows more editions, a list below lets you pick yours (year, country, format, label and
catalogue number, number of tracks): the form is filled in again from the one you pick. Or type the **barcode** from
the sleeve, or paste a release address: a MusicBrainz one, or with a Discogs token a Discogs one (Discogs answers
nothing without a token). Check what was filled in (another edition can have other sides or lengths) and save. This
sends one or two requests to MusicBrainz or Discogs with what you typed or pasted, only when you press the button or
pick an edition. A Discogs cover is never filled in (Discogs' images may not be kept). A vinyl edition without a
cover scan of its own gets the album's cover. *Fill in* works in *Edit* too: to complete a record you saved earlier
(a cover, lengths, another edition).

Added the same record to your Discogs collection later? When the collection is read (daily, or
with **Refresh from Discogs**) your own record is merged into the Discogs one when artist, title
and tracklist match: linked tracks and plays move to it. When the tracklists differ, *My records*
shows "Also in your Discogs collection" with a button to use the Discogs record instead.

## Limits

- A record filed under another artist than the song that plays (a song by Love Unlimited Orchestra on
  a record filed under Barry White; a guest act on someone else's album; a cover) is not found by the first song
  until its tracklist was read. With record guessing on (the default), two songs in a row usually find it: the
  guess finds your record, its tracklist is read and it is used as your record (see below). The first song or two
  are then not shown ahead. Opening the record once under *My records* has its tracklist read at once.
- A record whose Discogs entry has no track lengths still gets its names and cover, but the next
  track is predicted less often.
- After a side ends (30 seconds of silence, the record turned over) nothing is predicted: the first track
  of the new side is recognized first.
- If you own the same album twice (different pressings), the provider picks the one whose track
  lengths fit what it heard.
- A track that is on two of your records (a best-of and an album) is placed once the next track
  shows which record plays. Until then the provider shows the record where it opens a side (when
  a side was just put on), else the record you played most.

This application uses Discogs' API but is not affiliated with, sponsored or endorsed by Discogs.
'Discogs' is a trademark of Zink Media, LLC. Data provided by [Discogs](https://www.discogs.com/).

[Back to the README](../README.md)
