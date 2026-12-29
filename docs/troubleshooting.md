# Troubleshooting

The provider logs what it does and why at INFO level, in the Music Assistant log. Lines about the
recognition service name the one in use: `Shazam`, `AudD`, or `Shazam + AudD` (Shazam first, then AudD); below they are written as `AudD`.

| Log line | Meaning |
|---|---|
| `Passage … started` | Music started after silence; a new track is being listened to. |
| `Track boundary: … dBFS for 2.0s` | A silence gap was detected: track change, or the record ended. |
| `Analysis started: … silence<=-44.6dBFS resume>=-34.6dBFS (automatic, noise floor -48.6 dBFS)` | The silence thresholds this session uses; `still learning: defaults` until the noise level of this source is learned. |
| `Noise floor not learned yet and the music is quiet: silence <= … dBFS, music again >= … dBFS until it is` | A quiet source (a low input level): until its noise level is learned, the thresholds follow the music level instead of the defaults, so its music is not taken for silence. Logged once per session. |
| `Vinyl Recognizer held the event loop for at least … ms at …, which can make playback stutter. Please report this to its maintainer.` | Logged by Music Assistant itself (its loop watchdog, in versions from December 2026). At startup (`in setup`) it is fixed in 0.2.3. Seen while a record plays: please report it in an issue with the whole line (the location tells where). |
| `Skipping …: unsupported PCM …` | The source sends audio in a format the provider cannot read, so it is not recognized. 16-, 24- and 32-bit PCM (integer or float, mono or stereo) are supported; please report the format in this line in an issue. |
| `Noise floor learned: -48.6 dBFS from 5 quiet runs between music` / `Noise floor moved from …` | The noise level between tracks of this source was measured (about one record side), or changed by 1 dB or more (another turntable, preamp or volume): the thresholds follow it. |
| `Expected end of … at 245s` | The track's length is known: learning stops a few seconds before that moment. |
| `Track boundary (no gap): …` | The track should have ended but there was no silence (a gapless record): listening for the next track. |
| `… is at …s of the song, past its stored length (…s): stored AudD's …s instead` / `… played on past its stored length: that AudD length is no longer used` | The track kept playing after the length AudD reported earlier (another edit of the song): the length is replaced, or dropped until it is measured on your record. |
| `Passage … is part of the same play as passage …: one history entry` | The song went on after a quiet moment (within 20 s, not from its start again; a song with a quiet intro may be placed up to a minute earlier than its first part implied): the *Played* page keeps one entry for it. Also logged: `… continues the play before the gap (…, so the play before the gap began in its quiet intro)`. |
| `RECORD CONTEXT: Shazam names …, which is not on side A of …: one answer does not replace the predicted …; asking again` | Your record is known and predicts the track, but the service named a song that is not on that side. One such answer is often wrong (a cover, another live version), so the prediction stays and the service is asked again. The same line starting `A local match names …` is a weak match from your own fingerprints that disagrees with the record: with Shazam it waits for Shazam's answer. |
| `Shazam names … a second time: taken` | A second answer agreed: it is taken (a needle drop to another side, or another record went on). |
| `Asking Shazam once more about … a little later: the record does not back it; not learned until then` | A new name that none of your records backs: shown, and checked once more before it is learned. Then `Shazam confirms …` (learned), or `Shazam names it …, not …: asking once more`, and after a second other answer `… stays shown but is not learned`. |
| `RECORD CONTEXT: 12s of silence: showing the next track … until the music resumes or the side ends` | A long silence on a known record (often a quiet intro): the next track is shown instead of the source's own title; when the side has ended after all, the source's title comes back. |
| `Passage … started (stream started 2s after the source's previous session)` / `RECORD CONTEXT: record … of the previous session is in context (…s ago)` | Music Assistant restarted the audio analysis (for example after switching the output player): the song carries on as one play, and the record in context carries over (within 10 minutes). |
| `The gap before passage … was not the end of …` / `… went on from another position at …s of it: no length observed` | The same song came back after a quiet moment, or after you moved the needle within it: that was not the end of the track, so no length is measured. |
| `No longer showing the previous track: …` | A new track started that is not recognized yet: Music Assistant shows the source again instead of the previous title. |
| `Stream dropout: … ignored` | The audio stream delivered digital silence (a network/stream hiccup, not your record): the current track continues (up to 60 s in an identified track, 10 s otherwise). |
| `LOCAL HIT: … votes=8 moments=4 ratio=0.889` | Recognized locally. More votes means more certain (6+ from at least 2 distinct moments of sound needed in one check). |
| `LOCAL CANDIDATE: … votes=1 -> rejected` | A coincidental match, correctly ignored. |
| `AudD attempt n/20` / `AudD HIT` / `AudD: no match` | An AudD request and its outcome. |
| `Identified … via local after 31s` | The track was recognized (locally or via AudD), and when. |
| `LOCAL CANDIDATE: … votes=2 acc=4 -> pending` | A weak match; `acc` adds up the votes of this track that line up in time with an earlier play (6 needed). |
| `LOCAL HIT: … lookups=3 shift=+0.42s … -> accepted (time-consistent)` | Recognized from evidence added up over several lookups. |
| `Learned … references` | Fingerprints stored for future local recognition. |
| `not learning the parts of … that 2 earlier plays already cover` | A known track: nothing new to store for the parts two plays already cover. |
| `Position of … uncertain …` / `Position of … decided later` | Recognized locally, but where you are in the song was not certain yet (e.g. after a needle drop); a few seconds later more evidence settled it. |
| `Learned the length of … from Apple's catalogue` | A track learned from Shazam had no length yet: it came from Apple's public catalogue, without a Shazam request. |
| `… answered … after the passage was recognized locally: kept the local recognition` | Shazam made the provider wait; meanwhile the track was recognized locally, which wins. |
| `Asking AudD for the position of … (recognized locally)` | The position stayed uncertain: AudD is asked once for this track, and the answer is stored. |
| `AudD: no match: …` | AudD found nothing; the reason follows (e.g. `no result`, `error 300`). |
| `AudD sample has … stream hole(s)` | The stream had many short dropouts: the provider waits once for a cleaner sample (or sends it anyway). |
| `No answer about the title … (1/3): still in doubt, not learned yet` | The service named a track at an implausible position and the check got no answer: it is asked again later (up to 3 times); the track is learned only once the title is confirmed. |
| `Asking AudD whether … has ended` | After a needle drop, AudD's position said the track has ended, or the track plays on past its known length: the service is asked once more (up to 3 tries). `… heard at …s, within its length: its tail` means it still plays. |
| `AudD names … from …s: … was a needle drop and ended there` | That check found the next track: the track change is made where it began. |
| `Recognized … locally from …s, where AudD's first timecode said … would end` | The same check, done locally: the next track was recognized at the end AudD's position implied, without asking AudD. |
| `Local end check: … plays here, but from …s, not near the end …` | A known track was found after the implied end, but at a position that does not fit a needle drop: ignored. |
| `The gap at …s fits the end AudD's timecode implied` | After a needle drop, the silence came where AudD's position said the track would end: the position was right and is stored. |
| `Track …: observed length …s noted` / `… adopted` | A track's length was measured on your record; once two measurements agree it replaces AudD's length (needed on records without silence between tracks). |
| `Event loop stalled … ms` | Only with input recording or debug logging on: Music Assistant's main loop was late; the line names what the provider was doing. `gc light in a silence` (every pause, a few ms) and `gc full in a silence` (rare: only once memory has grown by a quarter, then in a silence of 30 s or after a side has ended; up to ~1 s on slower hardware) are the provider's memory clean-up, timed to fall in a silence. `nothing of ours`: none of the provider's work was running; `nothing labelled, but our code runs in …` names provider code that was busy in another thread (please include that line when you report a stall). |
| `Speed calibration: AudD missed at …; trying the same sample at up to N other speeds` | The source is not calibrated yet: the same sample goes to AudD at other speeds (once). |
| `Speed calibration: AudD named … from -2.00% to -1.00%: estimate -1.50%` | The speed AudD needs for this turntable was found; it is stored and used from now on. |
| `Speed calibration: AudD hit at …: estimate … -> …` | Every identification by AudD refines the learned speed a little. |
| `Speed calibration: AudD identified none of the last 3 tracks …` | An obscure record or a changed speed: the next track recognized locally will tell. |
| `Speed calibration: checking … on …, a track AudD knows` / `… the speed is fine` | The check: AudD still names a known track at the learned speed. |
| `Speed calibration: no song at any speed` | Probably a record AudD doesn't know; after two such tries calibration waits a day. |
| `No recognition service (Shazam off, no AudD API token)` | Only local recognition is possible. |
| `Shazam asked us to wait (HTTP 429, try 1 of 6) …` / `Shazam answered after 2 tries` | Shazam asked for a pause; the same request is sent again a little later. Now and then is normal; many of them mean another app on your network asks Shazam often too (Shazam limits per internet connection). |
| `Shazam failed: Shazam refused the request …; backing off …` | Shazam turned samples away for a while (it does that per internet connection); the provider tries again later and recognizes known tracks locally meanwhile. |

If nothing is recognized, check that the source allows audio analysis (in recent Music Assistant
Nightlies: **"Allow analysis of the audio input"** in the settings of the Sendspin player with
the audio input, or in the VBAN Receiver settings; on by default), that it is not left out under
*Only recognize these audio sources* (advanced; the log says `Not recognizing live source …`), and
that music is above the silence threshold (the `audio resumed at … dBFS`
log line shows the level; the `Analysis started` line shows the thresholds).

If recognition is suddenly slow (the service only after 40 s or more, few `LOCAL` lines), check whether
your Home Assistant host is busy: another add-on compiling or updating (ESPHome firmware
updates, for example) or a full memory/swap slows down the fingerprinting, which runs at low
priority so that playback never suffers. It recovers by itself once the host is quiet again.

[Back to the README](../README.md)
