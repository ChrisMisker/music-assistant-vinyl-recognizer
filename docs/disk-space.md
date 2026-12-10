# Disk space

The local fingerprint database lives on your Music Assistant server, in
`vinyl_recognizer/fingerprints.sqlite3` in its data folder (`/data` in the Home Assistant
add-on). **It grows as you play new music, and it can grow quickly**:

- each play of a ~3-minute track adds roughly **0.5 MB**;
- from version 0.7 each track keeps at most **two plays of each part of the song** (~1 MB for a
  3-minute track, more for longer ones); older plays are removed automatically. From 0.11 a play
  that is recognized locally does not learn the parts two earlier plays already cover, so a record
  you replay often hardly adds anything. With **faster recognition at
  the start** (on by default from 0.8) it is ~25 % more (~1.25 MB for a 3-minute track; measured over all test recordings in November 2026). (In 0.6.0 there is no limit yet:
  every play adds to the database.)

Rough upper limits from 0.7 (add ~25 % with fast start, on by default from 0.8):

| Your music | Database size (max) |
|---|---|
| 10 records (~100 tracks) | ~100 MB |
| 100 records (~1,000 tracks) | ~1 GB |
| 500 records (~5,000 tracks) | ~5 GB |

Things to keep in mind:
- **Home Assistant backups** include the Music Assistant add-on's data, so the database makes
  your backups larger too.
- On a small system (e.g. a Raspberry Pi or Home Assistant Green/Blue with limited storage), keep
  an eye on free disk space if you play a large collection.
- **Removing the provider** in Music Assistant deletes the database. There is no way yet to
  remove individual tracks (planned).

[Back to the README](../README.md)
