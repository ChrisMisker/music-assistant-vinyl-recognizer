"""Tests for the event-loop stall watcher (MA-independent)."""

from __future__ import annotations

import ast
import asyncio
import logging
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from vinyl_recognizer import loopwatch
from vinyl_recognizer.loopwatch import LoopWatch

if TYPE_CHECKING:
    import pytest


async def test_a_blocked_loop_is_logged_with_the_work_in_flight(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    watch = LoopWatch(logging.getLogger("test.loopwatch"))
    watch.start()
    await asyncio.sleep(0.05)
    async with watch.busy("fingerprint 1/4"):
        time.sleep(0.12)  # noqa: ASYNC251 - block the loop, as work holding the GIL would
        await asyncio.sleep(0.05)
    watch.stop()
    stalls = [r.getMessage() for r in caplog.records if "Event loop stalled" in r.getMessage()]
    assert stalls
    assert "fingerprint 1/4" in stalls[0]
    assert any("Event loop stalls stopped: 1 of" in r.getMessage() for r in caplog.records)


async def test_a_quiet_loop_logs_no_stall(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    watch = LoopWatch(logging.getLogger("test.loopwatch"))
    watch.start()
    await asyncio.sleep(0.15)
    watch.stop()
    assert not [r for r in caplog.records if "Event loop stalled" in r.getMessage()]


async def test_wrap_marks_calls_and_recent_work_is_named(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    caplog.set_level(logging.INFO)
    watch = LoopWatch(logging.getLogger("test.loopwatch"))

    async def lookup() -> int:
        return 7

    assert await watch.wrap("database", lookup)() == 7
    assert watch._describe(time.monotonic(), 0.1) == "database"  # ended just now
    monkeypatch.setattr(loopwatch, "INTERVAL_SECONDS", 0.0)
    assert watch._describe(time.monotonic() + 1, 0.1) == "nothing of ours"


async def test_timings_are_summarized_per_kind_of_work(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    watch = LoopWatch(logging.getLogger("test.loopwatch"))
    watch.start()

    def lookup(value: int) -> int:
        time.sleep(0.01)
        return value

    assert await watch.run_blocking(lookup, 3) == 3
    assert await watch.run_blocking(lookup, 4) == 4
    with watch.timed("evidence best"):
        pass
    watch.stop()
    timings = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Timings:")]
    assert len(timings) == 1
    assert "lookup 2x median" in timings[0]
    assert "evidence best 1x" in timings[0]


async def test_garbage_collections_are_timed_and_named(caplog: pytest.LogCaptureFixture) -> None:
    import gc  # noqa: PLC0415

    caplog.set_level(logging.INFO)
    watch = LoopWatch(logging.getLogger("test.loopwatch"))
    watch.start()
    gc.collect()
    assert watch._describe(time.monotonic(), 0.1).startswith("gc gen2")
    watch.stop()
    assert watch._on_gc not in gc.callbacks
    timings = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Timings:")]
    assert "gc gen2 1x" in timings[0]


def test_warm_up_runs() -> None:
    from vinyl_recognizer.fingerprints import warm_up  # noqa: PLC0415

    warm_up()


def _hold_the_loop(seconds: float) -> None:
    time.sleep(seconds)


async def test_stall_stacks_name_the_code_that_held_the_loop(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    watch = LoopWatch(logging.getLogger("test.loopwatch"))
    watch.start(sample_stacks=True)
    await asyncio.sleep(0.05)
    _hold_the_loop(0.2)
    await asyncio.sleep(0.05)
    watch.stop()
    stacks = [r.getMessage() for r in caplog.records if "stall stack at" in r.getMessage()]
    assert stacks
    assert all("_hold_the_loop" in stack for stack in stacks)
    assert len(stacks) <= loopwatch.STACK_SAMPLES


def _spin_in_a_thread(stop: threading.Event) -> None:
    while not stop.is_set():
        sum(range(1000))


async def test_stall_stacks_name_the_other_busy_threads(caplog: pytest.LogCaptureFixture) -> None:
    """A loop waiting for the GIL: the thread holding it shows up in 'other threads'."""
    caplog.set_level(logging.INFO)
    stop = threading.Event()
    worker = threading.Thread(target=_spin_in_a_thread, args=(stop,), name="spinner")
    worker.start()
    watch = LoopWatch(logging.getLogger("test.loopwatch"))
    watch.start(sample_stacks=True)
    await asyncio.sleep(0.05)
    _hold_the_loop(0.2)
    await asyncio.sleep(0.05)
    watch.stop()
    stop.set()
    worker.join()
    lines = [r.getMessage() for r in caplog.records if "other threads at" in r.getMessage()]
    assert len(lines) == 1
    assert "[spinner]" in lines[0]
    assert "_spin_in_a_thread" in lines[0]


async def test_no_stall_stacks_without_asking(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    watch = LoopWatch(logging.getLogger("test.loopwatch"))
    watch.start()
    await asyncio.sleep(0.05)
    _hold_the_loop(0.15)
    await asyncio.sleep(0.05)
    watch.stop()
    assert any("Event loop stalled" in r.getMessage() for r in caplog.records)
    assert not any("stall stack at" in r.getMessage() for r in caplog.records)


async def test_a_stall_nothing_labelled_explains_names_our_code_in_other_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #5: unlabelled work of ours in a worker thread is named, not 'nothing of ours'."""
    watch = LoopWatch(logging.getLogger("test.loopwatch"))
    monkeypatch.setattr(loopwatch, "INTERVAL_SECONDS", 0.0)
    assert watch._describe(time.monotonic(), 0.1) == "nothing of ours"
    stop = threading.Event()
    worker = threading.Thread(target=_spin_in_a_thread, args=(stop,), name="spinner")
    worker.start()
    try:
        # this test file stands in for the package's folder
        monkeypatch.setattr(loopwatch, "_PACKAGE_DIR", str(Path(__file__).resolve().parent))
        described = watch._describe(time.monotonic(), 0.1)
    finally:
        stop.set()
        worker.join()
    assert described.startswith("nothing labelled, but our code runs in "), described
    assert "test_loopwatch.py:" in described
    assert "_spin_in_a_thread [spinner]" in described


def test_the_provider_labels_all_its_work_in_worker_threads() -> None:
    """Every worker-thread call of the provider is named in the stall lines (loopwatch.busy)."""
    source = Path(provider_source()).read_text(encoding="utf-8")
    tree = ast.parse(source)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

    def in_busy(node: ast.AST) -> bool:
        while node in parents:
            node = parents[node]
            if isinstance(node, ast.AsyncWith) and any(
                isinstance(item.context_expr, ast.Call)
                and isinstance(item.context_expr.func, ast.Attribute)
                and item.context_expr.func.attr == "busy"
                for item in node.items
            ):
                return True
        return False

    bare = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and node.attr in {"to_thread", "run_in_executor"}
        and not in_busy(node)
    ]
    assert not bare, f"use self._loopwatch.run_blocking (or a busy block) at lines {bare}"


def provider_source() -> str:
    """Return the provider module's path without importing it (it needs Music Assistant)."""
    return str(Path(loopwatch.__file__).resolve().parent / "provider.py")
