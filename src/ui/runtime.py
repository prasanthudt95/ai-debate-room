"""Run the async debate engine behind a synchronous UI.

Streamlit re-runs the page script on every interaction, and an interaction
interrupts whatever the script was doing. So debate work does not run inside the
script: it runs on one long-lived asyncio loop in a background thread, and the
page polls a :class:`DebateJob` for live state (who is typing, partial text,
whether it has finished). A Stop button cancels the job, which cancels the
requests in flight.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import AsyncIterator, Callable, Coroutine
from concurrent.futures import Future
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any

from src.models.schemas import DebateEvent, EventType

logger = logging.getLogger(__name__)


class BackgroundLoop:
    """An asyncio event loop running forever in a daemon thread."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, name="debate-loop", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def submit(self, coro: Coroutine[Any, Any, Any]) -> Future:
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def run(self, coro: Coroutine[Any, Any, Any], timeout: float | None = None) -> Any:
        """Run a coroutine on the loop and wait for its result."""
        return self.submit(coro).result(timeout)


@dataclass
class DebateJob:
    """Live state of one engine call (a whole debate, a follow-up, a retry...)."""

    label: str
    typing: set[int] = field(default_factory=set)  # participants currently generating
    partial: dict[int, str] = field(default_factory=dict)  # streamed text so far
    phase: Any = None
    notes: list[str] = field(default_factory=list)  # plan notes, phase results
    events: int = 0
    done: bool = False
    cancelled: bool = False
    error: str | None = None
    future: Future | None = None

    def apply(self, event: DebateEvent) -> None:
        self.events += 1
        index = event.participant_index
        if event.type is EventType.PHASE_STARTED:
            self.phase = event.phase
            if event.detail:
                self.notes.append(event.detail)
        elif event.type is EventType.PHASE_COMPLETED and event.detail:
            self.notes.append(event.detail)
        elif event.type is EventType.TURN_STARTED and index is not None:
            self.typing.add(index)
            self.partial[index] = ""
        elif event.type is EventType.TOKEN and index is not None:
            self.partial[index] = self.partial.get(index, "") + event.delta
        elif index is not None and event.type in (
            EventType.TURN_COMPLETED,
            EventType.TURN_FAILED,
            EventType.TURN_SKIPPED,
        ):
            self.typing.discard(index)
            self.partial.pop(index, None)

    def cancel(self) -> None:
        if self.future is not None and not self.done:
            self.cancelled = True
            self.future.cancel()


def start_job(
    runner: BackgroundLoop,
    label: str,
    make_events: Callable[[], AsyncIterator[DebateEvent]],
    on_finish: Callable[[DebateJob], None] | None = None,
) -> DebateJob:
    """Start consuming an engine event stream on the background loop."""
    job = DebateJob(label=label)

    async def consume() -> None:
        try:
            async with aclosing(make_events()) as events:
                async for event in events:
                    job.apply(event)
        except asyncio.CancelledError:
            job.cancelled = True
            raise
        except Exception as exc:  # noqa: BLE001 - shown in the UI instead of crashing it
            logger.exception("job %s failed", label)
            job.error = str(exc) or type(exc).__name__
        finally:
            job.typing.clear()
            job.partial.clear()
            job.done = True
            if on_finish:
                on_finish(job)

    job.future = runner.submit(consume())
    return job
