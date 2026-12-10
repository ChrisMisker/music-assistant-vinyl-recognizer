# Limitations

These are known and documented on purpose. Some are being worked on.

- **Shazam is unofficial.** It may turn requests away for a while, or stop working altogether.
  Learned tracks are still recognized locally; new tracks then need [AudD](audd.md) or wait. See
  [Shazam](shazam.md).
- **Records without silence between tracks are only partly supported** (live albums, continuous
  sides, crossfades, DJ mixes). Without a gap the provider can't hear the track change. It uses the
  track's length (measured on your record, from your Discogs pressing, or from the recognition
  service): it stops learning a few seconds before the track should end, and a few seconds after
  that it starts listening for the next track, gap or not. When the next track is recognized, the
  provider corrects where the previous one really ended, and lengths measured on your record
  replace the others. When a track plays on past a length that turns out to be another edit's,
  that length is replaced or no longer used. Limits: until a track's length is measured, a few
  seconds of the next track can be learned under the previous name; real DJ mixes and long
  crossfades are not handled.
- **Live versions are hard.** Recognition services often don't recognize live recordings, and the
  length they report is often that of another version (the studio recording or another concert).
  On a live record, after a needle drop or when you start in the middle of a track, the next title
  can then come up to a few minutes late. It gets better every time you play the record: the
  provider measures the real lengths on your record and asks once where a track is when it doesn't
  know (up to 5 tries). With [Discogs](discogs.md) the lengths of your own pressing are known.
- **One long track** (for example a 20-minute classical piece) works: it is recognized once and
  learned to its end when its start and length are known (up to 30 minutes); otherwise learning
  stops after 10 minutes.
- **The same song on two different records** (for example an album and a greatest-hits LP with
  another mastering) is stored as one track. When the second record sounds different enough, its
  plays match the first record's only weakly: that track is then recognized more slowly on it (up
  to about 30 seconds), and a needle drop into it may need the recognition service. The provider
  does not learn the second record's version while two plays of the first already cover the song.
  Different pressings of the same mastering are not affected.
- **Without Discogs, the album shown is the recognition service's**, often a digital compilation
  rather than the LP you are playing: audio recognition identifies the recording, not your
  pressing. With [Discogs](discogs.md), records in your collection show their own names and cover.
- **Recognition takes a little time**: usually up to half a minute per track for new music, less
  for music you've played before. See [What to expect](what-to-expect.md).
- **During a short silence between tracks the last title stays visible.** After 12 seconds of
  silence (the side has ended, or an unusually long pause), or when the next track is not
  recognized at its first check, Music Assistant shows your source again.
- **The time shown on the player** is the position in the song when the provider knows where the
  song started and how long it is; otherwise it is the time since the source started.
- **Artwork is best effort:** from your Discogs record, or from the recognition service (Apple
  Music, Spotify or Deezer). Some recordings have none.
- **Live audio sources only.** Radio streams without song info are not supported yet.
- **The learned database can be edited only track by track** on the provider's page (rename,
  forget a track or one play); merging two tracks is not possible there yet. The database stays small on its own (at most about two plays of each part of a track are
  kept), and it is deleted when you remove the provider.

[Back to the README](../README.md)
