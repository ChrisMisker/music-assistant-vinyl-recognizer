"""
Music Assistant glue for Vinyl Recognizer.

The recognition logic lives in the engine package (MA-independent). This module only maps MA's
AudioAnalysisProvider lifecycle onto one RecognitionEngine per live analysis session and
uses public MA APIs: MediaType.AUDIO_SOURCE, _run_offloaded and report_stream_metadata.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aiohttp import web
from music_assistant_models.config_entries import (
    ConfigActionResult,
    ConfigEntry,
    ConfigValueOption,
)
from music_assistant_models.enums import ConfigEntryType, EventType, MediaType, ProviderFeature
from music_assistant_models.errors import MusicAssistantError
from music_assistant_models.streamdetails import StreamMetadata

from music_assistant.constants import MASS_LOGGER_NAME
from music_assistant.models.audio_analysis_provider import AudioAnalysisProvider

from .audd_client import AudDClient
from .collection import (
    RESYNC_MIN_AGE_SECONDS,
    CollectionStore,
    RecordLookup,
    SyncResult,
    resync_for_unknown,
    sync_collection,
)
from .database import DB_FILENAME, SCHEMA_VERSION, FingerprintDatabase, open_database
from .debug_samples import write_debug_sample
from .discogs import DiscogsClient
from .engine import GapSettings, Handover, RecognitionEngine
from .engine.rules import AUDD_FIRST_ATTEMPT_SECONDS, PLACEHOLDER, WITHDRAW_AFTER_SILENCE_SECONDS
from .fingerprints import DENSITY_DIVISOR, Fingerprints, PcmFormat, fingerprint_window, warm_up
from .guess import DiscogsFinder, MusicBrainzFinder, RecordGuesser
from .history import HistoryStore, PlayLog, PlayRecord, PlayUpdate
from .history_records import PlayedRecords
from .loopwatch import LoopWatch
from .musicbrainz import MusicBrainzClient
from .noise_floor import (
    NOISE_FLOOR_FILENAME,
    NoiseFloor,
    load_noise_floors,
    save_noise_floor,
)
from .page import PageApi, PageResponse
from .quiet_gc import FULL, LIGHT_SILENCE_SECONDS, Kind, QuietCollector
from .recording import (
    FLUSH_SECONDS,
    MAX_RECORDING_SECONDS,
    RECORDING_KEEP_DAYS,
    RECORDING_SPLIT_SILENCE_SECONDS,
    InputRecorder,
    SessionLog,
    remove_expired_recordings,
    split_action,
)
from .services import FallbackRecognizer
from .shazam_client import ShazamClient
from .snapshots import DatabaseSnapshots
from .sources import selected_match, source_key
from .speed_calibration import (
    CALIBRATION_FILENAME,
    UNCALIBRATED,
    SpeedCalibration,
    load_calibrations,
    save_calibration,
    start_from_setting,
)
from .switch_interval import SwitchInterval

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from music_assistant_models.config_entries import ProviderConfig
    from music_assistant_models.media_items import AudioFormat
    from music_assistant_models.provider import ProviderManifest
    from music_assistant_models.streamdetails import StreamDetails

    from music_assistant.mass import MusicAssistant
    from music_assistant.models.audio_analysis import AudioAnalysisData

    from .guess import RecordFinder

VERSION = "0.3.0"
STORAGE_SUBDIR = "vinyl_recognizer"
DEBUG_SUBDIR = "debug"
RECORDINGS_SUBDIR = "recordings"
# Experiment switch, no setting on purpose: with this file in the provider's data folder, new
# sessions are only recorded and timed, never recognized. It shows whether event-loop stalls (and
# Sendspin's 100 ms silences) happen without our work at all (2026-11-24).
RECORD_ONLY_FLAG = "record_only"
# Leaner still: with this file, new sessions are not recognized and not recorded either; only the
# event-loop stalls are timed (every 100 ms silence lines up with a stall, so stalls suffice).
WATCH_ONLY_FLAG = "watch_only"
# With this file, the stall watcher also logs where MA's event loop thread was during each stall
# (a few stack samples), to name the code behind the stalls that are "nothing of ours".
STALL_STACKS_FLAG = "stall_stacks"

CONF_AUDIO_SOURCES = "audio_sources"
CONF_USE_SHAZAM = "use_shazam"
CONF_AUDD_API_TOKEN = "audd_api_token"  # noqa: S105 - the name of a setting, not a secret
CONF_DISCOGS_TOKEN = "discogs_token"  # noqa: S105 - the name of a setting, not a secret
CONF_GUESS_RECORDS = "guess_records"
CONF_SILENCE_DBFS = "silence_threshold_dbfs"
CONF_RESUME_DBFS = "resume_threshold_dbfs"
CONF_SAVE_SAMPLES = "save_audd_samples"
CONF_FAST_START = "fast_start"
CONF_LEARNED_SPEED = "learned_speed"
CONF_LEARNED_SPEED_NONE = "learned_speed_none"
CONF_ACTION_RECHECK_SPEED = "recheck_speed"
CONF_AUDD_THOROUGH = "audd_thorough"
CONF_AUTO_SILENCE = "auto_silence_detection"
CONF_LEARNED_FLOOR = "learned_noise_floor"
CONF_LEARNED_FLOOR_NONE = "learned_noise_floor_none"
FAST_START_SECONDS = 30.0
CONF_RECORD_INPUT = "record_input_stream"
CONF_RECORD_MINUTES = "record_input_max_minutes"
MAX_RECORDING_MINUTES = 240  # 4 h: a few records (24 h until 2026-11-25; community-catalog#54)

DEFAULT_SILENCE_DBFS = -45
DEFAULT_RESUME_DBFS = -35
DEFAULT_MIN_GAP_SECONDS = 2
# after a session ends, wait this long before copying the database (late results land first)
SNAPSHOT_DELAY_SECONDS = 5.0


def _whole_seconds(value: Any) -> int | None:
    """Return a non-negative number of seconds as int (StreamMetadata wants int), else None."""
    if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
        return None
    return round(value)


# shown after a source in the list when the source itself does not allow analysis
NOT_ALLOWED = " (analysis not allowed)"
# passage seconds of the first Shazam sample: the first full 12-second window
SHAZAM_FIRST_ATTEMPT_SECONDS = 12.0
NOT_ALLOWED_REASON = (
    "This source does not allow analysis: turn on 'Allow analysis of the audio input' in its own "
    "settings."
)


# how long unload waits for the load-time background work (warm-up)
UNLOAD_WAIT_SECONDS = 30.0
# how often the Discogs task checks whether a new day began (it syncs once per local day)
DISCOGS_CHECK_SECONDS = 3600.0


def _remove_folder(folder: Path) -> None:
    """Delete a folder and everything in it; one retry for a file created meanwhile."""
    shutil.rmtree(folder, ignore_errors=True)
    if folder.exists():
        shutil.rmtree(folder, ignore_errors=True)


def _allows_analysis(source: object) -> bool:
    """Return False only when the source says it may not be analysed (older servers: True)."""
    return getattr(source, "allow_audio_analysis", True) is not False


class VinylRecognizerProvider(AudioAnalysisProvider):
    """Recognize live AudioSources locally first, with AudD as discovery fallback."""

    analysis_version = 2
    media_types = frozenset({MediaType.AUDIO_SOURCE})

    _db: FingerprintDatabase

    def __init__(
        self,
        mass: MusicAssistant,
        manifest: ProviderManifest,
        config: ProviderConfig,
        supported_features: set[ProviderFeature] | None = None,
    ) -> None:
        """Initialize provider state (the database opens in handle_async_init)."""
        super().__init__(mass, manifest, config, supported_features)
        self._engines: dict[str, RecognitionEngine] = {}
        # the source's own metadata at session start: shown again when our track has ended
        self._placeholders: dict[str, StreamMetadata | None] = {}
        self._calibration_lock = asyncio.Lock()
        self._noise_floor_lock = asyncio.Lock()
        self._calibration_keys: dict[str, str] = {}  # session id -> calibration key
        # calibration key (the source) -> what its last session left for the next (Handover)
        self._handovers: dict[str, Handover] = {}
        self._recorders: dict[str, tuple[InputRecorder, asyncio.Lock]] = {}
        self._session_logs: dict[str, SessionLog] = {}
        # sessions whose recording was split at a long silence, and their PCM format
        self._split_waiting: set[str] = set()
        # sessions in record-only mode (an experiment: no recognition at all, see RECORD_ONLY_FLAG)
        self._record_only: set[str] = set()
        self._formats: dict[str, PcmFormat] = {}
        # with input recording on or debug logging (debug aids), stalls of MA's event loop and
        # the time our work takes are logged too
        self._loopwatch = LoopWatch(self.logger)
        # the database between sessions, so a recording's start state needs no copy (debug aid)
        self._snapshots: DatabaseSnapshots | None = None
        self._snapshot_task: asyncio.Task[None] | None = None
        # Python's garbage collection, run in a silence between tracks (see quiet_gc.py): light in
        # every gap, the full walk only once the record ended
        self._quiet_gc = QuietCollector(full_silence_seconds=WITHDRAW_AFTER_SILENCE_SECONDS)
        # a shorter GIL switch interval while a session runs (see switch_interval.py)
        self._switch_interval = SwitchInterval()
        self._gc_done_in_gap: dict[str, Kind] = {}  # per session: what ran in its current silence
        self._unsubscribe_providers: Callable[[], None] = lambda: None
        # background work started at load (warm-up); unload waits for it
        self._load_tasks: list[asyncio.Task[Any]] = []
        self._collection: CollectionStore | None = None
        self._discogs: DiscogsClient | None = None  # one client: one pace for all requests
        self._records: RecordLookup | None = None
        self._shazam: ShazamClient | None = None  # one client: its Apple lengths are cached
        self._discogs_task: asyncio.Task[None] | None = None
        self._guesser: RecordGuesser | None = None
        self._musicbrainz: MusicBrainzClient | None = None
        self._resync_task: asyncio.Task[None] | None = None
        self._resync_tried = -RESYNC_MIN_AGE_SECONDS  # time.monotonic() of the last re-read
        self._play_log: PlayLog | None = None  # the play history behind the provider's page
        self._page: PageApi | None = None
        self._source_names: dict[str, str] = {}  # session id -> the source's name

    def _ma_musicbrainz(self) -> Callable[..., Awaitable[Any]] | None:
        """
        Return MA's MusicBrainz fetch (its mirror, throttler and cache), or None without one.

        The server's metadata README: a provider that needs MusicBrainz takes it from
        `mass.metadata.musicbrainz`. The searches the guess needs have no public method, so its
        client's get_data is used (OK'd by the MA maintainer, 2026-12-16); anything missing or
        failing sends the request to musicbrainz.org itself (MusicBrainzClient).
        """
        musicbrainz = self.mass.metadata.musicbrainz
        if musicbrainz is None:
            return None
        fetch: Callable[..., Awaitable[Any]] = musicbrainz._api_client.get_data  # noqa: SLF001
        return fetch

    async def handle_async_init(self) -> None:
        """Open the persistent fingerprint database off the event loop."""
        storage_dir = self._storage_dir()
        db_path = storage_dir / DB_FILENAME
        await self._loopwatch.run_blocking(storage_dir.mkdir, parents=True, exist_ok=True)
        self._db, moved_aside = await self._loopwatch.run_blocking(open_database, db_path)
        if moved_aside is not None:
            # updates reach users automatically: never stop on an old or damaged database
            self.logger.warning(
                "The fingerprint database could not be used (older format or damaged); "
                "started a new, empty one. The old file was kept as %s",
                moved_aside,
            )
        elif self._db.migrated_from is not None:
            self.logger.info(
                "Fingerprint database upgraded from schema version %d to %d; nothing was lost",
                self._db.migrated_from,
                SCHEMA_VERSION,
            )
        await self._remove_expired_recordings()
        # the server thaws the whole heap when it unloads a provider loaded at startup (#8957) and
        # then signals PROVIDERS_UPDATED: freeze again while a session runs (quiet_gc.py)
        self._unsubscribe_providers = self.mass.subscribe(
            lambda _event: self._quiet_gc.refreeze(), EventType.PROVIDERS_UPDATED
        )
        self._snapshots = DatabaseSnapshots(self._db, storage_dir)
        if self.config.get_value(CONF_RECORD_INPUT):
            # MA just started (nothing plays yet): the first recording can then reuse this copy
            self._save_snapshot_soon()
        else:
            await self._loopwatch.run_blocking(self._snapshots.remove)
        stats = await self._loopwatch.run_blocking(self._db.stats)
        self.logger.info(
            "Vinyl Recognizer v%s: db=%s tracks=%d references=%d landmarks=%d "
            "density=%.2f%% shazam=%s audd_token=%s discogs_token=%s",
            VERSION,
            db_path,
            stats.tracks,
            stats.references,
            stats.landmarks,
            100 / DENSITY_DIVISOR,
            "on" if self._use_shazam() else "off",
            "configured" if self._token() else "not configured",
            "configured" if self._discogs_token() else "not configured",
        )
        self._collection = CollectionStore(self._db)
        if token := self._discogs_token():
            self._discogs = DiscogsClient(self.mass.http_session, token)
            self._discogs_task = asyncio.get_running_loop().create_task(self._keep_collection())
        elif await self._loopwatch.run_blocking(self._collection.discogs_count):
            # Discogs API terms: keep its data no longer than needed (the token was removed);
            # records the user entered on the page stay
            await self._loopwatch.run_blocking(self._collection.clear)
            self.logger.info("Discogs token removed: forgot the cached Discogs collection")
        # the record context: the Discogs collection and the user's own records (both optional)
        # records not in the collection, guessed from the tracks heard: a Discogs search with
        # the user's token, else MusicBrainz (no account; through MA's own MusicBrainz)
        self._musicbrainz = MusicBrainzClient(
            self.mass.http_session,
            via_music_assistant=self._ma_musicbrainz,
            logger=self.logger,
        )
        if self.config.get_value(CONF_GUESS_RECORDS) is not False:
            finder: RecordFinder = (
                DiscogsFinder(self._discogs)
                if self._discogs is not None
                else MusicBrainzFinder(self._musicbrainz)
            )
            self._guesser = RecordGuesser(
                finder,
                self.logger,
                on_ready=self._records_changed,
                run_blocking=self._loopwatch.run_blocking,
            )
        self._records = RecordLookup(
            self._collection,
            self._discogs,
            self._loopwatch.run_blocking,
            on_unknown=self._resync_soon,
            guesser=self._guesser,
            # a side played before, for a record no search finds (the same setting: guessing)
            played=PlayedRecords(self._db) if self._guesser is not None else None,
            logger=self.logger,
        )
        history = HistoryStore(self._db)
        self._play_log = PlayLog(history, self._loopwatch.run_blocking, self.logger)
        self._page = PageApi(
            self._db,
            history,
            self._collection,
            self._discogs,
            self._loopwatch.run_blocking,
            self._now_playing,
            connect_discogs=self._connect_discogs,
            musicbrainz=self._musicbrainz,
            guesser=self._guesser,
        )
        # imports and first-call costs now, not during the first track (they stall MA's loop)
        self._load_tasks.append(
            self.mass.create_task(self._warm_up(), task_name=f"{self.domain}_warm_up")
        )

    async def get_config_entries(self) -> tuple[ConfigEntry, ...]:
        """Return the provider settings."""
        source_options = await self._audio_source_options()
        learned = await self._learned_speeds(source_options)
        floors = await self._learned_floors(source_options)
        return (
            ConfigEntry(
                key=CONF_USE_SHAZAM,
                type=ConfigEntryType.BOOLEAN,
                default_value=True,
                required=False,
                label="Use Shazam (optional, free, unofficial)",
                description=(
                    "Identifies music the provider has not learned yet with Shazam, for free and "
                    "without an account. Only a Shazam fingerprint of a 12-second sample is sent, "
                    "no audio; the track's length is looked up in Apple's public music catalogue. "
                    "This uses Shazam's unofficial API, which is against Shazam's terms of use: "
                    "Shazam may slow it down or stop it at any time. Turn it off to use only AudD "
                    "(below) or only the tracks learned so far."
                ),
            ),
            ConfigEntry(
                key=CONF_AUDD_API_TOKEN,
                type=ConfigEntryType.SECURE_STRING,
                required=False,
                label="AudD API token (optional)",
                description=(
                    "AudD is a paid recognition service (free trial). With Shazam on, AudD only "
                    "gets a sample when Shazam does not know a track or refuses (at most one "
                    "request per 90 seconds); with Shazam off, AudD identifies new music. Get a "
                    "token at https://dashboard.audd.io"
                ),
            ),
            ConfigEntry(
                key=CONF_DISCOGS_TOKEN,
                type=ConfigEntryType.SECURE_STRING,
                required=False,
                label="Discogs personal access token (optional)",
                description=(
                    "Optional. Lets the provider read your record collection on Discogs, so it "
                    "knows the tracklists of your records. Create a token on discogs.com under "
                    "Settings > Developers > Generate new token. The collection is read once a "
                    "day. Data provided by Discogs."
                ),
            ),
            ConfigEntry(
                key=CONF_GUESS_RECORDS,
                type=ConfigEntryType.BOOLEAN,
                default_value=True,
                required=False,
                advanced=True,
                label="Guess records that are not in your collection",
                description=(
                    "After two recognized tracks in a row that are on none of your records, the "
                    "record that plays is looked up: on Discogs with your token (the titles; the "
                    "artist too only when the titles alone find nothing), else on MusicBrainz (artist and title, no account). While it fits, "
                    "the next track is shown as it starts and confirmed by a recognition. Nothing "
                    "is added to your collection."
                ),
            ),
            ConfigEntry(
                key=CONF_AUDIO_SOURCES,
                type=ConfigEntryType.STRING,
                default_value=[],
                options=source_options,
                multi_value=True,
                required=False,
                advanced=True,
                label="Only recognize these audio sources",
                description=(
                    "Leave empty to recognize every live audio source that allows it (the "
                    "default). Which sources allow it is set in each source's own settings: "
                    "'Allow analysis of the audio input' (e.g. the Sendspin device or VBAN "
                    "Receiver; on by default; turn it off for an input that should not be "
                    "listened to, such as a microphone). Choose sources here to recognize only "
                    "those, e.g. only your turntable. A source marked '(analysis not allowed)' has "
                    "it off and is not recognized until you turn it on."
                ),
            ),
            ConfigEntry(
                key=CONF_AUDD_THOROUGH,
                type=ConfigEntryType.BOOLEAN,
                default_value=False,
                required=False,
                advanced=True,
                label="Ask AudD more often (live and gapless records)",
                description=(
                    "Shazam is always asked every 30 seconds while music is still unidentified. "
                    "With Shazam off, AudD slows down to every 90 seconds after three tries; this "
                    "asks AudD every 30 seconds too. Helps on live and gapless records, where "
                    "tracks run into each other, but uses more AudD requests (about 8 instead of "
                    "5 for a 4-minute track AudD does not know)."
                ),
            ),
            # what calibration learned, per source (read-only; shown only while it is on)
            ConfigEntry(
                key=CONF_LEARNED_SPEED if learned else CONF_LEARNED_SPEED_NONE,
                type=ConfigEntryType.LABEL,
                required=False,
                label=f"Learned speed for AudD: {learned}"
                if learned
                else (
                    "Speed for AudD not calibrated yet: it is found the first time AudD misses a "
                    "track"
                ),
                translation_params=[learned] if learned else None,
                description=(
                    "AudD recognizes a sample only when its speed is very close to the recording "
                    "it knows, and most turntables run a little fast or slow. The first time AudD "
                    "misses a track, the same sample is tried at other speeds (a one-off of "
                    "usually about 10, at most about 25 extra AudD requests per source); every "
                    "later identification refines the speed. Local recognition is not affected. "
                    "'(?)' means found once and not confirmed yet."
                ),
                advanced=True,
            ),
            ConfigEntry(
                key=CONF_ACTION_RECHECK_SPEED,
                type=ConfigEntryType.ACTION,
                action=CONF_ACTION_RECHECK_SPEED,
                required=False,
                advanced=True,
                label="Check the learned speed again",
                description=(
                    "For a new turntable, cartridge or speed adjustment: the next track that is "
                    "recognized locally is sent to AudD once at the learned speed; if AudD no "
                    "longer names it, the speed is searched again on that track (usually about "
                    "10 requests) and the learned speed moves part of the way towards it, as with "
                    "an identification, so one odd sample cannot throw it away. This also happens "
                    "by itself after 3 tracks in a row AudD did not identify."
                ),
            ),
            ConfigEntry(
                key=CONF_FAST_START,
                type=ConfigEntryType.BOOLEAN,
                default_value=True,
                required=False,
                advanced=True,
                label="Faster recognition at the start of known tracks",
                description=(
                    "Stores more fingerprints of the first 30 seconds of every track, so a record "
                    "you play again from the start is usually recognized within 12-18 seconds "
                    "without asking AudD. Uses about 25 % more disk space; turn off for a very "
                    "large collection. Applies to tracks learned (or played again) from now on."
                ),
            ),
            ConfigEntry(
                key=CONF_AUTO_SILENCE,
                type=ConfigEntryType.BOOLEAN,
                default_value=True,
                required=False,
                advanced=True,
                label="Automatic silence detection",
                description=(
                    "Learns the noise level of each source between tracks (the quiet groove of a "
                    "record) and puts the silence thresholds just above it, so track changes are "
                    "found on any turntable, preamp or input level. Until about one record side "
                    "has been heard, the default thresholds apply, lowered for a quiet source. "
                    "Turn off to use the fixed thresholds below."
                ),
            ),
            # what the silence detection learned, per source (read-only; shown while it is on)
            ConfigEntry(
                key=CONF_LEARNED_FLOOR if floors else CONF_LEARNED_FLOOR_NONE,
                type=ConfigEntryType.LABEL,
                required=False,
                advanced=True,
                label=f"Learned noise level between tracks: {floors}"
                if floors
                else (
                    "Noise level between tracks not learned yet: it is measured in the gaps "
                    "between tracks (about one record side)"
                ),
                translation_params=[floors] if floors else None,
                description=(
                    "Measured per source in the quiet gaps between tracks. Audio up to 4 dB above "
                    "it counts as silence; 14 dB above it, the music has started again."
                ),
                depends_on=CONF_AUTO_SILENCE,
                depends_on_value=True,
            ),
            ConfigEntry(
                key=CONF_SILENCE_DBFS,
                type=ConfigEntryType.INTEGER,
                default_value=DEFAULT_SILENCE_DBFS,
                required=False,
                advanced=True,
                label="Silence threshold (dBFS)",
                description=(
                    "Used when automatic silence detection is off: audio at or below this level "
                    "counts towards a track gap."
                ),
                depends_on=CONF_AUTO_SILENCE,
                depends_on_value=False,
            ),
            ConfigEntry(
                key=CONF_RESUME_DBFS,
                type=ConfigEntryType.INTEGER,
                default_value=DEFAULT_RESUME_DBFS,
                required=False,
                advanced=True,
                label="Resume threshold (dBFS)",
                description=(
                    "Used when automatic silence detection is off: audio at or above this level "
                    "ends a track gap."
                ),
                depends_on=CONF_AUTO_SILENCE,
                depends_on_value=False,
            ),
            ConfigEntry(
                key=CONF_SAVE_SAMPLES,
                type=ConfigEntryType.BOOLEAN,
                default_value=False,
                required=False,
                advanced=True,
                label="Save recognition samples for debugging",
                description=(
                    "Keep the last 250 audio samples sent to the recognition service (AudD), with "
                    "their outcome and "
                    "measurements, in the provider's data folder (debug/). Only for "
                    "troubleshooting; they stay on this server."
                ),
            ),
            ConfigEntry(
                key=CONF_RECORD_INPUT,
                type=ConfigEntryType.BOOLEAN,
                default_value=False,
                required=False,
                advanced=True,
                label="Record the input stream for debugging",
                description=(
                    "Temporarily record the live input exactly as the recognizer receives it "
                    "(WAV, about 10 MB per minute), with the recognizer's log of each session and "
                    "a copy of the fingerprint database at its start (about the size of the "
                    "database), in the provider's data folder (recordings/), up to the maximum "
                    "below; then it "
                    "stops by itself. Only for troubleshooting recognition: every recording is "
                    f"deleted automatically {RECORDING_KEEP_DAYS} days after it started. The files "
                    "stay on this server (and are included in Home Assistant backups meanwhile)."
                ),
            ),
            ConfigEntry(
                key=CONF_RECORD_MINUTES,
                type=ConfigEntryType.INTEGER,
                default_value=MAX_RECORDING_SECONDS // 60,
                range=(10, MAX_RECORDING_MINUTES),
                required=False,
                advanced=True,
                depends_on=CONF_RECORD_INPUT,
                label="Maximum recording (minutes)",
                description=(
                    "Total length of all input recordings kept on this server (about 10 MB per "
                    "minute). When it is reached, recording stops until recordings are removed."
                ),
            ),
        )

    async def _audio_source_options(self) -> list[ConfigValueOption]:
        options: list[ConfigValueOption] = []
        for provider in list(self.mass.providers):
            try:
                if ProviderFeature.AUDIO_SOURCE not in provider.supported_features:
                    continue
                get_sources = getattr(provider, "get_audio_sources", None)
                if get_sources is None:
                    continue
                options.extend(
                    ConfigValueOption(
                        source_key(provider.instance_id, source.item_id),
                        title=f"{provider.name}: {source.name}"
                        + ("" if _allows_analysis(source) else NOT_ALLOWED),
                        # MA never analyses such a source (its own setting): greyed out, not chosen
                        disabled=not _allows_analysis(source),
                        disabled_reason=None if _allows_analysis(source) else NOT_ALLOWED_REASON,
                    )
                    for source in await get_sources()
                )
            except Exception:
                self.logger.debug("Could not enumerate AudioSources", exc_info=True)
        options.sort(key=lambda option: str(option.title or option.value).casefold())
        return options

    def _setting_int(self, key: str, default: int) -> int:
        value = self.config.get_value(key)
        if isinstance(value, bool) or not isinstance(value, int | float | str):
            return default
        try:
            return int(value)
        except ValueError:
            return default

    def _recording_seconds(self) -> float:
        value = self.config.get_value(CONF_RECORD_MINUTES)
        if isinstance(value, bool) or not isinstance(value, int | float | str):
            return float(MAX_RECORDING_SECONDS)
        try:
            minutes = float(value)
        except ValueError:
            return float(MAX_RECORDING_SECONDS)
        return max(1.0, min(MAX_RECORDING_MINUTES, minutes)) * 60

    async def _speed_calibration(self, key: str) -> SpeedCalibration:
        """Return the stored speed calibration of a source, or a new one at 0 %."""
        stored = await self._loopwatch.run_blocking(
            load_calibrations, self._storage_dir() / CALIBRATION_FILENAME
        )
        return stored.get(key) or start_from_setting(0.0)

    async def _learned_speeds(self, source_options: list[ConfigValueOption]) -> str:
        """Return e.g. 'Sendspin: Lenco -1.45 %' for every calibrated source, '' if none."""
        try:
            stored = await self._loopwatch.run_blocking(
                load_calibrations, self._storage_dir() / CALIBRATION_FILENAME
            )
        except Exception:  # noqa: BLE001 - the settings page must always open
            return ""
        names = {
            str(option.value).partition("|")[2]: str(option.title).removesuffix(NOT_ALLOWED)
            for option in source_options
        }
        parts = [
            f"{names.get(key, key)} {cal.estimate:+.2f} %" + ("" if cal.calibrated else " (?)")
            for key, cal in sorted(stored.items())
            if cal.state != UNCALIBRATED
        ]
        return ", ".join(parts)

    def _auto_silence(self) -> bool:
        value = self.config.get_value(CONF_AUTO_SILENCE)
        return True if value is None else bool(value)

    async def _noise_floor(self, key: str) -> NoiseFloor | None:
        """Return the stored noise floor of a source (a new one if none), or None when off."""
        if not self._auto_silence():
            return None
        stored = await self._loopwatch.run_blocking(
            load_noise_floors, self._storage_dir() / NOISE_FLOOR_FILENAME
        )
        return stored.get(key) or NoiseFloor()

    async def _learned_floors(self, source_options: list[ConfigValueOption]) -> str:
        """Return e.g. 'Sendspin: Lenco -48.6 dBFS (silence below -44.6)', '' if none."""
        if not self._auto_silence():
            return ""
        try:
            stored = await self._loopwatch.run_blocking(
                load_noise_floors, self._storage_dir() / NOISE_FLOOR_FILENAME
            )
        except Exception:  # noqa: BLE001 - the settings page must always open
            return ""
        names = {
            str(option.value).partition("|")[2]: str(option.title).removesuffix(NOT_ALLOWED)
            for option in source_options
        }
        parts = [
            f"{names.get(key, key)} {learned:.1f} dBFS (silence below {floor.silence_dbfs:.1f})"
            for key, floor in sorted(stored.items())
            if (learned := floor.learned) is not None
        ]
        return ", ".join(parts)

    async def _store_noise_floor(self, key: str, noise_floor: NoiseFloor) -> None:
        async with self._noise_floor_lock:
            await self._loopwatch.run_blocking(
                save_noise_floor, self._storage_dir() / NOISE_FLOOR_FILENAME, key, noise_floor
            )

    async def handle_config_action(
        self, action: str
    ) -> tuple[ConfigEntry, ...] | ConfigActionResult | None:
        """Handle the settings buttons."""
        if action != CONF_ACTION_RECHECK_SPEED:
            return await super().handle_config_action(action)
        path = self._storage_dir() / CALIBRATION_FILENAME
        live = {
            key: engine.speed.calibration
            for key, engine in self._calibration_engines()
            if engine.speed.calibration is not None
        }
        stored = await self._loopwatch.run_blocking(load_calibrations, path)
        checked = 0
        for key, calibration in {**stored, **live}.items():
            if calibration.request_check():
                checked += 1
                await self._store_calibration(key, calibration)
        self.logger.info(
            "Speed calibration: check requested from the settings for %d source(s)", checked
        )
        if not checked:
            return ConfigActionResult(
                message="No source has a learned speed yet: it is found the first time AudD "
                "misses a track."
            )
        return ConfigActionResult(
            message="The learned speed is checked on the next track that is recognized locally."
        )

    def _calibration_engines(self) -> list[tuple[str, RecognitionEngine]]:
        return [
            (self._calibration_keys[session_id], engine)
            for session_id, engine in self._engines.items()
            if session_id in self._calibration_keys
        ]

    async def _store_calibration(self, key: str, calibration: SpeedCalibration) -> None:
        snapshot = SpeedCalibration.from_json(calibration.to_json())  # the engine keeps changing it
        async with self._calibration_lock:
            await self._loopwatch.run_blocking(
                save_calibration, self._storage_dir() / CALIBRATION_FILENAME, key, snapshot
            )

    def _fast_start(self) -> bool:
        value = self.config.get_value(CONF_FAST_START)
        return True if value is None else bool(value)

    def _use_shazam(self) -> bool:
        value = self.config.get_value(CONF_USE_SHAZAM)
        return True if value is None else bool(value)

    def _recognition_service(self) -> tuple[Any, str]:
        """Return (WAV -> metadata, its name): Shazam, AudD, Shazam with AudD as backup, or none."""
        token = self._token()
        audd = AudDClient(self.mass.http_session, token).recognize if token else None
        if not self._use_shazam():
            return audd, "AudD"
        if self._shazam is None:
            self._shazam = ShazamClient(self.mass.http_session, logger=self.logger)
        if audd is None:
            return self._shazam.recognize, "Shazam"
        return FallbackRecognizer(self._shazam.recognize, audd, self.logger), "Shazam + AudD"

    def _token(self) -> str:
        return str(self.config.get_value(CONF_AUDD_API_TOKEN) or "").strip()

    def _selected_sources(self) -> set[str]:
        value = self.config.get_value(CONF_AUDIO_SOURCES)
        if isinstance(value, str):
            return {value} if value else set()
        if isinstance(value, list):
            return {str(item) for item in value}
        return set()

    def _source_enabled(self, streamdetails: StreamDetails) -> bool:
        """Every live source that allows analysis, unless the user chose only some (advanced)."""
        if not (selected := self._selected_sources()):
            return True
        loaded = {provider.instance_id for provider in list(self.mass.providers)}
        match = selected_match(selected, streamdetails.provider, streamdetails.item_id, loaded)
        if match is not None and match != source_key(streamdetails.provider, streamdetails.item_id):
            self.logger.info(
                "Recognizing live source %s|%s: selected earlier as %s (that provider is gone, "
                "e.g. Sendspin Source merged into Sendspin); re-select it in this provider's "
                "settings to make this permanent",
                streamdetails.provider,
                streamdetails.item_id,
                match,
            )
        return match is not None

    async def _start_analysis(
        self, session_id: str, streamdetails: StreamDetails, audio_format: AudioFormat
    ) -> bool:
        """Accept enabled live sources in a supported PCM format."""
        if streamdetails.media_type != MediaType.AUDIO_SOURCE:
            return False
        if not self._source_enabled(streamdetails):
            self.logger.info(
                "Not recognizing live source %s|%s: only other sources are chosen under "
                "'Only recognize these audio sources' in this provider's settings",
                streamdetails.provider,
                streamdetails.item_id,
            )
            return False
        fmt = PcmFormat(
            sample_rate=int(audio_format.sample_rate),
            channels=int(audio_format.channels or 0),
            sample_width=max(1, int(audio_format.bit_depth or 16) // 8),
            content_type=str(audio_format.content_type.value),
        )
        if fmt.channels not in (1, 2) or (
            fmt.sample_width,
            fmt.content_type.removeprefix("pcm_"),
        ) not in ((2, "s16le"), (3, "s24le"), (4, "f32le"), (4, "s32le")):
            self.logger.warning(
                "Skipping %s: unsupported PCM %s/%dch/%d-bit",
                session_id,
                fmt.content_type,
                fmt.channels,
                fmt.sample_width * 8,
            )
            return False
        silence = self._setting_int(CONF_SILENCE_DBFS, DEFAULT_SILENCE_DBFS)
        resume = max(silence, self._setting_int(CONF_RESUME_DBFS, DEFAULT_RESUME_DBFS))
        min_gap = DEFAULT_MIN_GAP_SECONDS
        recognize, service_name = self._recognition_service()
        # per device: the item id survives a source moving to another provider instance
        calibration_key = str(streamdetails.item_id)
        calibration = await self._speed_calibration(calibration_key)
        self._calibration_keys[session_id] = calibration_key
        noise_floor = await self._noise_floor(calibration_key)
        silence_now, resume_now = (
            (float(silence), float(resume))
            if noise_floor is None
            else (noise_floor.silence_dbfs, noise_floor.resume_dbfs)
        )
        self.logger.info(
            "Analysis started: session=%s source=%s|%s format=%dHz/%dch/%s "
            "silence<=%.1fdBFS resume>=%.1fdBFS (%s) gap>=%ds AudD speed correction %+.1f%% (%s) "
            "fast start %s",
            session_id,
            streamdetails.provider,
            streamdetails.item_id,
            fmt.sample_rate,
            fmt.channels,
            fmt.content_type,
            silence_now,
            resume_now,
            "fixed"
            if noise_floor is None
            else (
                f"automatic, noise floor {noise_floor.learned:.1f} dBFS"
                if noise_floor.learned is not None
                else "automatic, still learning: defaults, lower for quiet music"
            ),
            min_gap,
            calibration.estimate,
            f"automatic, {calibration.state}",
            "on" if self._fast_start() else "off",
        )
        self._placeholders[session_id] = streamdetails.stream_metadata
        server_froze = self._quiet_gc.server_freezes
        self._quiet_gc.hold()  # Python's own collections walk only new objects (quiet_gc.py)
        if self._quiet_gc.server_freezes and not server_froze:
            self.logger.info(
                "Music Assistant keeps its startup objects out of garbage collection: the heap "
                "stays frozen between sessions too"
            )
        self._switch_interval.hold()
        self._engines[session_id] = RecognitionEngine(
            fmt=fmt,
            gap_settings=GapSettings(float(silence), float(resume), float(min_gap)),
            fingerprint=lambda pcm, divisor: self._fingerprint(pcm, fmt, divisor),
            db=self._db,
            audd=self._loopwatch.wrap("recognition", recognize) if recognize else None,
            service_name=service_name,
            # Shazam knows the start of a track (2026-12-10: 40 of 40 samples from 0 and 6 s named),
            # AudD often not: Shazam gets the first full window, AudD waits for 24 s
            first_attempt_seconds=SHAZAM_FIRST_ATTEMPT_SECONDS
            if self._use_shazam()
            else AUDD_FIRST_ATTEMPT_SECONDS,
            run_blocking=self._loopwatch.run_blocking,
            timed=self._loopwatch.timed,
            publish=lambda metadata: self._publish(session_id, metadata),
            spawn=lambda coro: self.mass.create_task(coro, task_name=f"{self.domain}_recognition"),
            logger=self.logger,
            save_sample=self._save_sample if self.config.get_value(CONF_SAVE_SAMPLES) else None,
            audd_speed_percent=0.0,
            fast_start_seconds=FAST_START_SECONDS if self._fast_start() else 0.0,
            # Shazam is free and finds a sample at any turntable speed: ask it every 30 s, without
            # the speed pattern (measured 2026-12-25: +1 % samples 0 hits of 29, all-0 % finds the
            # same songs with fewer requests), and keep AudD's speed calibration for AudD alone
            audd_thorough=self._use_shazam() or bool(self.config.get_value(CONF_AUDD_THOROUGH)),
            vary_speed=not self._use_shazam(),
            speed_calibration=None if self._use_shazam() else calibration,
            save_calibration=lambda cal: self._store_calibration(calibration_key, cal),
            noise_floor=noise_floor,
            save_noise_floor=lambda floor: self._store_noise_floor(calibration_key, floor),
            records=self._records,
            play_log=lambda event: self._log_play(session_id, event),
            # Shazam is free: every track predicted from the record is heard once (2026-12-10)
            check_predictions=self._use_shazam(),
            # a learned Shazam track without a length: Apple's catalogue, not another Shazam call
            catalogue_length=self._shazam.apple_length
            if self._use_shazam() and self._shazam is not None
            else None,
            handover=self._handovers.pop(calibration_key, None),
        )
        self._source_names[session_id] = await self._source_name(streamdetails)
        watch_only = await self._loopwatch.run_blocking(
            (self._storage_dir() / WATCH_ONLY_FLAG).exists
        )
        if watch_only or await self._loopwatch.run_blocking(
            (self._storage_dir() / RECORD_ONLY_FLAG).exists
        ):
            self._record_only.add(session_id)
            self.logger.warning(
                "%s mode (%s exists): this session is %s, but not recognized (no fingerprints, "
                "no database, no AudD)",
                "Watch-only" if watch_only else "Record-only",
                WATCH_ONLY_FLAG if watch_only else RECORD_ONLY_FLAG,
                "only timed (event-loop stalls)" if watch_only else "recorded and timed",
            )
        stall_stacks = await self._loopwatch.run_blocking(
            (self._storage_dir() / STALL_STACKS_FLAG).exists
        )
        if stall_stacks:
            self.logger.warning(
                "Stall stacks (%s exists): each event-loop stall also logs where the loop was",
                STALL_STACKS_FLAG,
            )
        if (
            watch_only
            or stall_stacks
            or self.config.get_value(CONF_RECORD_INPUT)
            or self.logger.isEnabledFor(logging.DEBUG)
        ):
            self._loopwatch.start(sample_stacks=stall_stacks)  # debug aid: stalls and timings
        if self.config.get_value(CONF_RECORD_INPUT) and not watch_only:
            await self._start_recording(session_id, fmt)
        return True

    async def _warm_up(self) -> None:
        started = time.monotonic()
        try:
            await self._loopwatch.run_blocking(warm_up)
        except Exception:
            self.logger.debug("Fingerprint warm-up failed", exc_info=True)
            return
        self.logger.debug("Fingerprinting warmed up in %.1fs", time.monotonic() - started)
        if self._collection is None:
            return
        # the collection's index too, now and not at the first track on none of the records,
        # in the middle of a song (issue #5: ~0.5 s of GIL on an HA Green for 2,000 tracks)
        started = time.monotonic()
        try:
            await self._loopwatch.run_blocking(self._collection.collection_index)
        except Exception:
            self.logger.debug("Collection index warm-up failed", exc_info=True)
            return
        self.logger.debug("Collection index built in %.2fs", time.monotonic() - started)

    async def _remove_expired_recordings(self) -> None:
        """Delete recordings older than RECORDING_KEEP_DAYS: they are temporary."""
        folder = self._storage_dir() / RECORDINGS_SUBDIR
        if removed := await self._loopwatch.run_blocking(remove_expired_recordings, folder):
            self.logger.info(
                "Deleted %d input recording(s) older than %d days (recordings are temporary)",
                removed,
                RECORDING_KEEP_DAYS,
            )

    async def _start_recording(self, session_id: str, fmt: PcmFormat) -> None:
        self._formats[session_id] = fmt
        await self._remove_expired_recordings()
        folder = self._storage_dir() / RECORDINGS_SUBDIR
        max_seconds = self._recording_seconds()
        recorder = await self._loopwatch.run_blocking(
            lambda: InputRecorder(folder, fmt, max_seconds=max_seconds)
        )
        if recorder.budget <= 0:
            self.logger.warning(
                "Input recording is on, but %s already holds the maximum of %d minutes: "
                "remove the recordings (scripts/fetch-recordings.sh --delete) to record again",
                folder,
                max_seconds // 60,
            )
            return
        self._recorders[session_id] = (recorder, asyncio.Lock())
        log_path = folder / f"{recorder.started}.log"
        # parts made at startup log on the logger of that moment (named after the domain); Music
        # Assistant renames the provider's logger to the instance name once it is loaded
        startup_logger = logging.getLogger(f"{MASS_LOGGER_NAME}.{self.domain}")
        self._session_logs[session_id] = await self._loopwatch.run_blocking(
            functools.partial(SessionLog, self.logger, log_path, also=startup_logger)
        )
        # the database as it is when the recording starts: replaying against a later copy would
        # include what was learned (and pruned) during this very recording
        if session_id not in self._record_only and self._snapshots is not None:
            if (pending := self._snapshot_task) is not None and not pending.done():
                await asyncio.shield(pending)  # a copy of the session before: let it finish
            started = time.monotonic()
            async with self._loopwatch.busy("database copy"):
                reused = await asyncio.to_thread(
                    self._snapshots.place, folder / f"{recorder.started}_db.sqlite3"
                )
            self.logger.info(
                "Database at the start of this recording: %s (%.1fs)",
                "the copy made after the previous session (unchanged since)"
                if reused
                else "copied now (changed since the last copy)",
                time.monotonic() - started,
            )
        self.logger.info(
            "Recording the input of session %s to %s (%.0f of %d minutes left); provider v%s, "
            "source %dHz/%dch/%s, speed correction %+.1f%%, fast start %s",
            session_id,
            folder,
            recorder.budget / 60,
            max_seconds // 60,
            VERSION,
            fmt.sample_rate,
            fmt.channels,
            fmt.content_type,
            self._engines[session_id].base_speed_percent,
            "on" if self._fast_start() else "off",
        )

    async def _maybe_split_recording(self, session_id: str, engine: RecognitionEngine) -> None:
        """End the recording at a long silence and start a new one when music returns."""
        action = split_action(
            recording=session_id in self._recorders,
            waiting=session_id in self._split_waiting,
            in_gap=engine.segment.gap.in_gap,
            silence_seconds=engine.segment.gap.silence_seconds,
        )
        if action == "split":
            await self._stop_recording(session_id)
            self._split_waiting.add(session_id)
            self._save_snapshot_soon()  # silence now: the next recording can reuse this copy
            self.logger.info(
                "Recording split after %ds of silence; the next recording starts with the music",
                int(RECORDING_SPLIT_SILENCE_SECONDS),
            )
        elif action == "resume" and (fmt := self._formats.get(session_id)) is not None:
            self._split_waiting.discard(session_id)
            await self._start_recording(session_id, fmt)

    async def _record(self, session_id: str, pcm_chunk: bytes) -> None:
        if (entry := self._recorders.get(session_id)) is None:
            return
        recorder, lock = entry
        with self._loopwatch.timed("recording chunk"):
            recorder.add(pcm_chunk)
        if recorder.buffered_seconds < FLUSH_SECONDS:
            return
        async with lock, self._loopwatch.busy("recording"):
            await asyncio.to_thread(recorder.flush)
        if recorder.full:
            self._recorders.pop(session_id, None)
            self.logger.info(
                "Input recording stopped: the maximum of %d minutes is reached",
                recorder.max_seconds // 60,
            )

    async def _stop_recording(self, session_id: str) -> None:
        if (entry := self._recorders.pop(session_id, None)) is not None:
            recorder, lock = entry
            async with lock:
                await self._loopwatch.run_blocking(recorder.flush)
                await self._loopwatch.run_blocking(recorder.close)
        if (session_log := self._session_logs.pop(session_id, None)) is not None:
            await self._loopwatch.run_blocking(session_log.close)

    def _collect_garbage_soon(
        self, session_id: str, ended_silence_seconds: float | None = None
    ) -> None:
        """
        Run Python's garbage collection now if none of our sources is in the music (quiet_gc.py).

        session_id: the source whose silence asks; ended_silence_seconds: its session ended, in a
        silence this long (0 in the music). Light or full: QuietCollector.choose decides.
        """
        silences = [engine.segment.gap.silence_seconds for engine in self._engines.values()]
        # the longest silence any source still needs (quiet_gc: short after a side's last track)
        full_after = max(
            (engine.full_collection_silence() for engine in self._engines.values()),
            default=None,
        )
        if ended_silence_seconds is not None:
            silences.append(ended_silence_seconds)
        quiet = (
            bool(silences)
            and not self._record_only
            and all(engine.passage is None for engine in self._engines.values())
        )
        kind = self._quiet_gc.choose(
            min(silences, default=0.0),
            quiet=quiet,
            done=self._gc_done_in_gap.get(session_id),
            at_session_end=ended_silence_seconds is not None,
            full_after=full_after,
        )
        if kind is None:
            return
        if ended_silence_seconds is None:
            self._gc_done_in_gap[session_id] = kind  # once per kind and silence, not every chunk
        self._quiet_gc.running = True
        self.mass.create_task(self._collect_garbage(kind), task_name=f"{self.domain}_gc")

    async def _collect_garbage(self, kind: Kind) -> None:
        started = time.monotonic()
        try:
            async with self._loopwatch.busy(f"gc {kind} in a silence"):
                found = await asyncio.to_thread(self._quiet_gc.collect, kind)
            elapsed_ms = (time.monotonic() - started) * 1000
        finally:
            self._quiet_gc.collected()
        if not self.logger.isEnabledFor(logging.DEBUG):
            return
        # no listing of the whole heap for this line (gc.get_objects stalled an HA Green 164-206 ms
        # after each full walk, issue #5): the next light collection counts the frozen heap anyway
        base, since = self._quiet_gc.frozen_base, self._quiet_gc.frozen_since
        self.logger.debug(
            "Collected garbage in a silence (%s): %d unreachable objects, %.0f ms%s",
            kind,
            found,
            elapsed_ms,
            f", frozen heap {base} +{since} (full walk at +25%)"
            if base is not None
            else ", frozen heap counted at the next light collection"
            if kind == FULL
            else "",
        )

    def _save_snapshot_soon(self) -> None:
        """Copy the database for the next recording while nothing plays (a debug aid)."""
        if self._snapshots is None or not self.config.get_value(CONF_RECORD_INPUT):
            return
        if self._recorders:  # another source is recording, so music plays: copy later
            return
        if self._snapshot_task is not None and not self._snapshot_task.done():
            return
        self._snapshot_task = asyncio.get_running_loop().create_task(self._save_snapshot())

    async def _save_snapshot(self) -> None:
        if self._snapshots is None:
            return
        await asyncio.sleep(SNAPSHOT_DELAY_SECONDS)  # late results of the session land first
        started = time.monotonic()
        try:
            async with self._loopwatch.busy("database copy (between sessions)"):
                copied = await asyncio.to_thread(self._snapshots.save)
        except Exception:
            self.logger.warning("Could not copy the database for the next recording", exc_info=True)
            return
        self.logger.debug(
            "Database copy for the next recording: %s (%.1fs)",
            "made" if copied else "not needed (unchanged, or changed while copying)",
            time.monotonic() - started,
        )

    async def _save_sample(self, wav: bytes, info: dict[str, Any]) -> None:
        async with self._loopwatch.busy("debug sample"):
            await asyncio.to_thread(
                write_debug_sample, self._storage_dir() / DEBUG_SUBDIR, wav, info
            )

    async def _fingerprint(self, pcm: bytes, fmt: PcmFormat, divisor: int) -> Fingerprints:
        # _run_offloaded keeps CPU work below playback (MA's analysis pool + solo lock).
        async with self._loopwatch.busy(f"fingerprint 1/{divisor}"):
            hashes: Fingerprints = await self._run_offloaded(fingerprint_window, pcm, fmt, divisor)
        return hashes

    def _publish(self, session_id: str, metadata: dict[str, Any]) -> bool:
        # Newer MA returns bool (False = stop recognizing); slightly older Nightlies
        # (e.g. the one this was first tested on) return None. Only False is a refusal.
        if metadata.get(PLACEHOLDER):
            # MA has no public way to withdraw reported metadata mid-session: show the
            # source's own placeholder again (what MA showed before anything was recognized).
            placeholder = self._placeholders.get(session_id) or StreamMetadata(
                title="Unknown track"
            )
            return self.report_stream_metadata(session_id, placeholder) is not False
        accepted = self.report_stream_metadata(
            session_id,
            StreamMetadata(
                title=metadata["title"],
                artist=metadata.get("artist"),
                album=metadata.get("album"),
                image_url=metadata.get("artwork"),
                uri=metadata.get("uri"),
                duration=_whole_seconds(metadata.get("playback_duration_seconds")),
                elapsed_time=_whole_seconds(metadata.get("elapsed_seconds")),
                elapsed_time_last_updated=(
                    time.time() if metadata.get("elapsed_seconds") is not None else None
                ),
            ),
        )
        return accepted is not False

    def _storage_dir(self) -> Path:
        return Path(self.mass.storage_path) / STORAGE_SUBDIR

    async def _connect_discogs(self, token: str) -> str:
        """
        Check a Discogs token from the page, then save it in this provider's settings.

        One Discogs request (whose token is it); Music Assistant checks the page user's right to
        change the settings, stores the token encrypted and reloads the provider a second later,
        which then reads the collection. Returns the Discogs username. The token is never logged.
        """
        username = await DiscogsClient(self.mass.http_session, token).username()
        try:
            await self.mass.config.save_provider_config(
                self.domain, {CONF_DISCOGS_TOKEN: token}, instance_id=self.instance_id
            )
        except (MusicAssistantError, ValueError, KeyError) as err:  # permissions, validation
            self.logger.warning(
                "Saving the Discogs token from the page failed: %s", type(err).__name__
            )
            msg = "Music Assistant did not save the token. Enter it in the provider's settings instead."
            raise ValueError(msg) from None
        self.logger.info("Discogs connected from the page: Music Assistant reloads the provider")
        return username

    def _discogs_token(self) -> str:
        return str(self.config.get_value(CONF_DISCOGS_TOKEN) or "").strip()

    def _records_changed(self) -> None:
        """Look the playing passages up again: a record was guessed."""
        for engine in self._engines.values():
            engine.records_changed()

    def _resync_soon(self) -> None:
        """Read the collection again for a track on none of the records (at most every 10 min)."""
        if self._discogs is None or self._collection is None:
            return
        if self._resync_task is not None and not self._resync_task.done():
            return
        if time.monotonic() - self._resync_tried < RESYNC_MIN_AGE_SECONDS:
            return  # also after a failed read: not at every track
        self._resync_task = asyncio.get_running_loop().create_task(self._resync())

    async def _resync(self) -> None:
        assert self._collection is not None
        assert self._discogs is not None
        try:
            result = await resync_for_unknown(
                self._discogs,
                self._collection,
                time.strftime("%Y-%m-%d"),
                self._loopwatch.run_blocking,
                time.time(),
            )
        except Exception:  # best effort: the daily read goes on
            self._resync_tried = time.monotonic()
            self.logger.exception("Reading the Discogs collection again failed")
            return
        # Only a read that happened (or failed) waits 10 min here. When the list was read less
        # than 10 min ago nothing happened, and the next unknown track must try again: setting
        # this before the call made both waits add up (2026-12-14, Jim Croce: a record added
        # back on Discogs was not read for the rest of the side).
        if result is not None:
            self._resync_tried = time.monotonic()
            self.logger.info("A track is on none of your records: Discogs collection read again")
            await self._log_sync(result)

    async def _keep_collection(self) -> None:
        """Read the Discogs collection once per local day (not again on a restart that day)."""
        assert self._collection is not None
        assert self._discogs is not None
        client = self._discogs
        username = None  # the token's own account
        while True:
            today = time.strftime("%Y-%m-%d")
            try:
                result = await sync_collection(
                    client, self._collection, username, today, self._loopwatch.run_blocking
                )
            except Exception:  # never let a Discogs surprise end the task for good
                self.logger.exception("Reading the Discogs collection failed")
            else:
                await self._log_sync(result)
            await asyncio.sleep(DISCOGS_CHECK_SECONDS)

    async def _log_sync(self, result: SyncResult) -> None:
        assert self._collection is not None
        if result.error is not None:
            self.logger.warning(
                "Discogs collection only partly read (%s); trying again later", result.error
            )
        elif not result.skipped:
            releases, tracks = await self._loopwatch.run_blocking(self._collection.counts)
            self.logger.info(
                "Discogs collection read: %d records (%d new, %d removed), %d "
                "tracklists fetched; %d records with %d tracks cached",
                result.releases,
                result.added,
                result.removed,
                result.tracklists,
                releases,
                tracks,
            )
        for name in result.merged:
            self.logger.info(
                "Your own record %s is in your Discogs collection now: merged into it", name
            )

    async def unload(self, is_removed: bool = False) -> None:  # noqa: FBT001, FBT002 - MA API
        """Unload; when the user removes the provider, also delete its fingerprint database."""
        self._unsubscribe_providers()
        for task in (self._discogs_task, self._resync_task):
            if task is not None:
                task.cancel()
        if self._guesser is not None:
            self._guesser.close()
        if self._play_log is not None:
            await self._play_log.close()
        for session_id in list(self._recorders) + list(self._session_logs):
            await self._stop_recording(session_id)
        if self._snapshot_task is not None:
            self._snapshot_task.cancel()
        self._quiet_gc.release()
        self._switch_interval.release()
        # let the load-time work finish (its worker threads cannot be cancelled): a database
        # read in flight while the folder is deleted would create the file again (CI, 0.10)
        if pending := [task for task in self._load_tasks if not task.done()]:
            await asyncio.wait(pending, timeout=UNLOAD_WAIT_SECONDS)
        await super().unload(is_removed)
        if is_removed:
            storage_dir = self._storage_dir()
            await self._loopwatch.run_blocking(_remove_folder, storage_dir)
            if await self._loopwatch.run_blocking(storage_dir.exists):
                self.logger.warning("Provider removed, but %s could not be deleted", storage_dir)
            else:
                self.logger.info(
                    "Provider removed: deleted its fingerprint database %s", storage_dir
                )

    # ---------------------------------------------------------------- the provider's page

    def _log_play(self, session_id: str, event: PlayRecord | PlayUpdate) -> None:
        """Pass an engine's play report to the history, with the source's name."""
        if self._play_log is None or session_id in self._record_only:
            return
        if isinstance(event, PlayRecord):
            event = replace(event, source=self._source_names.get(session_id))
        self._play_log.report(event)

    async def _source_name(self, streamdetails: StreamDetails) -> str:
        """Return the source's name as the settings list it, e.g. 'Sendspin: Lenco'."""
        key = source_key(streamdetails.provider, streamdetails.item_id)
        for option in await self._audio_source_options():
            if option.value == key and option.title:
                return str(option.title).removesuffix(NOT_ALLOWED)
        return str(streamdetails.item_id)

    def _now_playing(self) -> list[dict[str, Any]]:
        """Return what each running session plays now, for the page."""
        playing = []
        for session_id, engine in self._engines.items():
            passage = engine.passage
            shown = (passage.shown or passage.metadata or {}) if passage is not None else {}
            playing.append(
                {
                    "source": self._source_names.get(session_id),
                    "artist": shown.get("artist"),
                    "title": shown.get("title"),
                    "listening": passage is not None,
                }
            )
        return playing

    async def handle_page_request(self, request: web.Request, path: str) -> web.StreamResponse:
        """Serve the provider's page: what was played, learned tracks, the user's records."""
        if self._page is None:
            return web.Response(status=503, text="Vinyl Recognizer is still starting.")
        body = await request.read() if request.method == "POST" else b""
        answer: PageResponse = await self._page.handle(
            request.method, path, dict(request.query), body, can_edit=_may_edit()
        )
        if answer.html is not None:
            return web.Response(text=answer.html, content_type="text/html", charset="utf-8")
        return web.json_response(answer.payload, status=answer.status)

    async def process_pcm_chunk(self, session_id: str, pcm_chunk: bytes) -> None:
        """Feed a chunk; returns immediately (heavy work runs in tasks)."""
        if (engine := self._engines.get(session_id)) is not None:
            if session_id not in self._record_only:
                with self._loopwatch.timed("chunk"):  # level, gap detection, buffering
                    engine.feed(pcm_chunk)
                if engine.passage is not None:
                    self._gc_done_in_gap.pop(session_id, None)
                elif (
                    engine.segment.gap.silence_seconds >= LIGHT_SILENCE_SECONDS
                    and self._gc_done_in_gap.get(session_id) != FULL
                ):
                    self._collect_garbage_soon(session_id)
            if self._recorders or self._split_waiting:
                await self._maybe_split_recording(session_id, engine)
        if self._recorders:
            try:
                await self._record(session_id, pcm_chunk)
            except Exception:
                # a debug recording must never affect recognition or the stream
                self._recorders.pop(session_id, None)
                self.logger.exception("Input recording failed and was stopped")

    async def cancel(self, session_id: str) -> None:
        """End a live session and drop its in-memory state (the DB is untouched)."""
        self._placeholders.pop(session_id, None)
        key = self._calibration_keys.pop(session_id, None)
        # a player switch or a reconnect ends a session in the music: no full collection then
        ended_silence = 0.0
        if (engine := self._engines.pop(session_id, None)) is not None:
            if engine.passage is None:
                ended_silence = engine.segment.gap.silence_seconds
            handover = engine.close()
            if key is not None:
                self._handovers[key] = handover  # a player switch starts a new session
            self.logger.info("Analysis ended: session=%s", session_id)
        self._source_names.pop(session_id, None)
        if not self._engines:
            self._loopwatch.stop()
            self._quiet_gc.release()
            self._switch_interval.release()
        recorded = session_id in self._recorders and session_id not in self._record_only
        await self._stop_recording(session_id)
        self._split_waiting.discard(session_id)
        self._record_only.discard(session_id)
        self._formats.pop(session_id, None)
        if recorded:
            self._save_snapshot_soon()  # the session ended: copy now, not when the next starts
        self._collect_garbage_soon(session_id, ended_silence)
        self._gc_done_in_gap.pop(session_id, None)
        await super().cancel(session_id)

    async def _finalize(self, session_id: str) -> AudioAnalysisData | None:
        """Live sources are never finalized; nothing is stored in MA either way."""
        self._placeholders.pop(session_id, None)
        self._calibration_keys.pop(session_id, None)
        if (engine := self._engines.pop(session_id, None)) is not None:
            engine.close()
        if not self._engines:
            self._loopwatch.stop()
        await self._stop_recording(session_id)
        self._split_waiting.discard(session_id)
        self._record_only.discard(session_id)
        self._formats.pop(session_id, None)
        return None


def _may_edit() -> bool:
    """Return whether the page's user may rename or forget tracks (manages provider settings)."""
    try:
        from music_assistant_models.auth import Scope  # noqa: PLC0415 - newer servers only

        from music_assistant.controllers.webserver.helpers.auth_middleware import (  # noqa: PLC0415
            get_current_user,
            has_scope,
        )
    except ImportError:
        return False
    user = get_current_user()
    return user is not None and has_scope(user, Scope.CONFIG_PROVIDERS_WRITE)
