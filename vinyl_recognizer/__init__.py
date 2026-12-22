"""Vinyl Recognizer provider for Music Assistant."""

from __future__ import annotations

import asyncio
import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

    from music_assistant_models.config_entries import ProviderConfig
    from music_assistant_models.provider import ProviderManifest

    from music_assistant.mass import MusicAssistant

    from .provider import VinylRecognizerProvider


async def setup(
    mass: MusicAssistant, manifest: ProviderManifest, config: ProviderConfig
) -> VinylRecognizerProvider:
    """Initialize the provider instance."""
    module = await _import_provider()
    provider: VinylRecognizerProvider = module.VinylRecognizerProvider(mass, manifest, config)
    return provider


async def _import_provider() -> ModuleType:
    """
    Import the provider module in a thread, not on the event loop.

    It is imported here, not at the top, so the MA-independent modules (engine, database,
    fingerprints, ...) can be imported and unit-tested without Music Assistant installed. Music
    Assistant imports this package in a thread, but an import inside setup() runs on the event
    loop: numpy, scipy and the engine held it for ~390 ms at every start (MA's loop watchdog,
    2026-12-22). MA's own helper serializes it with its other imports; older servers without it
    get a plain thread.
    """
    try:
        from music_assistant.helpers.util import import_module_in_thread  # noqa: PLC0415
    except ImportError:
        return await asyncio.to_thread(importlib.import_module, ".provider", __name__)
    module: ModuleType = await import_module_in_thread(".provider", __name__)
    return module
