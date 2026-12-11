"""Threads and Turns. Mirrors ``packages/code-sdk/src/thread.ts`` and ``exec-process.ts``.

The SDK holds only the Session id: every Turn starts a new ``mcode exec`` process and continues
the Session with ``--session``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import sys
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable
from types import TracebackType
from typing import Any

from ._args import build_exec_args, validate_run_options
from ._cli import ResolvedCli
from ._items import ItemAccumulator
from ._protocol import parse_event_line
from .errors import (
    MCodeError,
    MCodeNotFoundError,
    MCodeProtocolError,
    MCodeRunError,
    ThreadBusyError,
    error_for_exit,
    error_for_result,
)
from .types import ExecResult, RunOptions, ThreadEvent, ThreadOptions, Turn

STDERR_TAIL_BYTES = 64 * 1024
#: CLI runtime shutdown budget. Cancellation waits at least this long before SIGKILL so a CLI that
#: is already shutting down can still persist the Turn and write ``exec.completed``.
CLI_SHUTDOWN_BUDGET_S = 60.0
#: Slack for work the CLI does (access, Session and model resolution) before it starts its own
#: ``timeout_ms`` timer; the SDK's timer starts at spawn.
CLI_STARTUP_SLACK_S = 30.0
#: Cancel signal → SIGKILL. Read at call time so tests can shorten it.
CANCEL_GRACE_S = CLI_SHUTDOWN_BUDGET_S
#: Extra time after ``timeout_ms`` before the SDK force-kills a CLI that did not stop itself.
BACKSTOP_EXTRA_S = CLI_SHUTDOWN_BUDGET_S + CLI_STARTUP_SLACK_S
#: After stdout ends or ``exec.completed`` arrives, how long to allow the CLI to exit.
TERMINATE_GRACE_S = 5.0
_KILL_REAP_S = 5.0
_ITERATOR_CLOSE_S = 2.0
#: After the CLI exits, how long to keep reading stdout. A grandchild process that inherited the
#: pipe can keep it open indefinitely.
EXIT_DRAIN_S = 2.0
_EXIT_POLL_S = 0.05
_STDOUT_LINE_LIMIT = 64 * 1024 * 1024


class ThreadHost:
    """What a Thread needs from its owning client."""

    def __init__(
        self,
        *,
        config_path: str | None,
        child_env: Callable[[], dict[str, str]],
        prepare_cli: Callable[[], Awaitable[ResolvedCli]],
    ) -> None:
        self.config_path = config_path
        self.child_env = child_env
        self.prepare_cli = prepare_cli


# Strong references to background cleanups of abandoned Turns, so they are not garbage collected.
_BACKGROUND_CLOSES: set[asyncio.Task[None]] = set()


def _forget_close(task: asyncio.Task[None]) -> None:
    _BACKGROUND_CLOSES.discard(task)
    if not task.cancelled():
        task.exception()


class _TurnIterator:
    """What ``async for`` iterates. Python never calls ``aclose()`` on an iterator left by
    ``break`` or by an exception in the loop body (PEP 525), so the Turn is closed in the
    background as soon as this iterator is dropped without being exhausted."""

    def __init__(self, turn: StreamedTurn) -> None:
        self._turn = turn
        self._done = False
        self._reading = False

    def __aiter__(self) -> _TurnIterator:
        return self

    async def __anext__(self) -> ThreadEvent:
        if self._done:
            raise StopAsyncIteration
        if self._reading:
            raise RuntimeError("Another read is already pending on this StreamedTurn.")
        self._reading = True
        try:
            return await self._turn.events.__anext__()
        except BaseException:
            self._done = True
            raise
        finally:
            self._reading = False

    def __del__(self) -> None:
        if not self._done:
            self._done = True
            # Never raise from a finalizer, for example during interpreter shutdown.
            with contextlib.suppress(Exception):
                self._turn._close_in_background()


class _TurnEvents:
    """The direct iterator view shares the turn's read and close coordination."""

    def __init__(self, turn: StreamedTurn) -> None:
        self._turn = turn

    def __aiter__(self) -> _TurnEvents:
        return self

    async def __anext__(self) -> ThreadEvent:
        return await self._turn._read()

    async def aclose(self) -> None:
        await self._turn.aclose()


class StreamedTurn:
    """Events of one running Turn. Iterate with ``async for``; leaving the loop early (``break``,
    an exception, or task cancellation) cancels the Turn and stops the CLI (SIGTERM, then SIGKILL
    after a grace period). The next Turn on the same Thread waits for that shutdown to finish."""

    def __init__(
        self,
        events: AsyncIterator[ThreadEvent],
        cancel: Callable[[], None],
        finalize: Callable[[], Awaitable[None]],
        *,
        on_event: Callable[[ThreadEvent], None] | None = None,
    ) -> None:
        self.events = _TurnEvents(self)
        self._events = events
        self._cancel = cancel
        self._finalize = finalize
        self._on_event = on_event
        self._loop = asyncio.get_running_loop()
        # Open before a close task exists, closing while it runs, closed once it settles.
        self._closing: asyncio.Task[None] | None = None
        self._pending_read: asyncio.Future[ThreadEvent] | None = None

    def __aiter__(self) -> AsyncIterator[ThreadEvent]:
        return _TurnIterator(self)

    async def _read(self) -> ThreadEvent:
        if self._closing is not None:
            raise StopAsyncIteration
        if self._pending_read is not None:
            raise RuntimeError("Another read is already pending on this StreamedTurn.")
        read = asyncio.ensure_future(self._events.__anext__())
        self._pending_read = read
        try:
            # A cancelled caller raises here, while a read cancelled by close just becomes done.
            await asyncio.wait({read})
            if self._closing is not None:
                raise StopAsyncIteration
            event = read.result()
            # Publish the event and its Session ID together while this Turn is still open.
            if self._on_event is not None:
                self._on_event(event)
            return event
        except BaseException:
            await self.aclose()
            raise
        finally:
            self._pending_read = None

    def _start_close(self) -> asyncio.Task[None]:
        """Starts closing the Turn once; every caller shares the same task. Must run on the loop."""
        if self._closing is None:
            task = self._loop.create_task(self._close(self._pending_read))
            self._closing = task
            _BACKGROUND_CLOSES.add(task)
            task.add_done_callback(_forget_close)
        return self._closing

    def _close_in_background(self) -> None:
        """Starts closing the Turn without waiting. Safe to call from ``__del__``."""
        if self._closing is not None or self._loop.is_closed():
            return
        try:
            running: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        try:
            if running is self._loop:
                self._start_close()
            else:
                self._loop.call_soon_threadsafe(self._close_in_background)
        except RuntimeError:  # The loop closed meanwhile; nothing is left to clean up from here.
            pass

    async def _wait_closing(self) -> None:
        """Waits for a close that is already in progress, if any."""
        if self._closing is not None and not self._closing.done():
            await asyncio.shield(self._closing)

    def cancel(self) -> None:
        """Asks the CLI to stop (SIGTERM). The stream then ends with the CLI's final events."""
        self._cancel()

    async def aclose(self) -> None:
        """Stops the Turn if it is still running and releases the Thread."""
        await asyncio.shield(self._start_close())

    async def _close(self, pending_read: asyncio.Future[ThreadEvent] | None) -> None:
        shutdown = asyncio.ensure_future(self._finalize())
        teardown = self._loop.create_task(self._close_events(pending_read))
        # A reader can delay cancellation. Keep supervising teardown after the close deadline.
        _BACKGROUND_CLOSES.add(teardown)
        teardown.add_done_callback(_forget_close)
        try:
            done, _ = await asyncio.wait({teardown}, timeout=_ITERATOR_CLOSE_S)
            if done:
                teardown.result()
        finally:
            await shutdown

    async def _close_events(self, pending_read: asyncio.Future[ThreadEvent] | None) -> None:
        if pending_read is not None:
            pending_read.cancel()
            await asyncio.gather(pending_read, return_exceptions=True)
        aclose = getattr(self._events, "aclose", None)
        if aclose is not None:
            await aclose()

    async def __aenter__(self) -> StreamedTurn:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()


class _Exec:
    """One ``mcode exec`` child process."""

    def __init__(self, proc: asyncio.subprocess.Process) -> None:
        self.proc = proc
        self.stderr_tail = ""
        self._loop = asyncio.get_running_loop()
        self._drain_deadline: float | None = None
        self._reap_deadline: float | None = None
        self._cancel_kill: asyncio.TimerHandle | None = None
        #: Set when the ``timeout_ms`` backstop had to kill the CLI.
        self.backstop_fired = False
        self._stderr_task = self._loop.create_task(self._drain_stderr())
        self._exit_task = self._loop.create_task(self._watch_exit())

    async def _watch_exit(self) -> None:
        # ``Process.wait()`` resolves only after every pipe is closed, so a grandchild that
        # inherited stdout or stderr would hold it. ``returncode`` is set once the CLI is reaped.
        try:
            while self.proc.returncode is None:
                if self._reap_deadline is not None and self._loop.time() >= self._reap_deadline:
                    raise asyncio.TimeoutError
                await asyncio.sleep(_EXIT_POLL_S)
            self._note_exit()
        finally:
            # A descendant can also inherit stdin and leave the prompt write blocked in drain().
            stdin = self.proc.stdin
            if stdin is not None and stdin.transport.get_write_buffer_size():
                stdin.transport.abort()
            if self._cancel_kill is not None:
                self._cancel_kill.cancel()

    def _note_exit(self) -> None:
        if self._drain_deadline is None and self.proc.returncode is not None:
            self._drain_deadline = self._loop.time() + EXIT_DRAIN_S

    async def _drain_stderr(self) -> None:
        assert self.proc.stderr is not None
        while chunk := await self.proc.stderr.read(65536):
            text = self.stderr_tail + chunk.decode("utf-8", "replace")
            self.stderr_tail = text[-STDERR_TAIL_BYTES:]

    async def finish_stderr(self) -> None:
        """Collects the remaining diagnostics within the post-exit pipe deadline."""
        self._note_exit()
        remaining = EXIT_DRAIN_S
        if self._drain_deadline is not None:
            remaining = max(0.0, self._drain_deadline - self._loop.time())
        # Closing can cancel an event read while shutdown is collecting the same stderr tail.
        done, _ = await asyncio.wait({self._stderr_task}, timeout=remaining)
        if done and not self._stderr_task.cancelled():
            self._stderr_task.result()

    def kill_for_timeout(self) -> None:
        """The ``timeout_ms`` backstop: the CLI did not stop on its own, so kill it."""
        if self._kill():
            self.backstop_fired = True

    def _kill(self) -> bool:
        if self.proc.returncode is not None or self._reap_deadline is not None:
            return False
        self._reap_deadline = self._loop.time() + _KILL_REAP_S
        with contextlib.suppress(ProcessLookupError):
            self.proc.kill()
        return True

    async def read_line(self) -> bytes:
        """Next stdout line, ``b""`` at the end. Once the CLI has exited, the rest of its output is
        read for at most ``EXIT_DRAIN_S``: a grandchild holding the pipe must not stall the Turn."""
        assert self.proc.stdout is not None
        self._note_exit()
        if self._drain_deadline is not None and self._loop.time() >= self._drain_deadline:
            return b""
        read = self._loop.create_task(self.proc.stdout.readline())
        try:
            if self._drain_deadline is None:
                await asyncio.wait({read, self._exit_task}, return_when=asyncio.FIRST_COMPLETED)
                self._note_exit()
                if self._drain_deadline is None:
                    if self._exit_task.done():
                        self._exit_task.result()
                    return read.result()
            remaining = self._drain_deadline - self._loop.time()
            if remaining <= 0:
                return b""
            done, _ = await asyncio.wait({read}, timeout=remaining)
            return read.result() if done and self._loop.time() < self._drain_deadline else b""
        finally:
            if not read.done():
                read.cancel()
                await asyncio.gather(read, return_exceptions=True)
            elif not read.cancelled():
                read.exception()

    def interrupt(self, grace: float | None = None) -> None:
        """Asks the CLI to cancel. SIGTERM is the CLI's cancel signal, like SIGINT, but has its own
        one-shot handler: after a terminal Ctrl+C already delivered SIGINT to the CLI's process
        group, a second SIGINT would hit the default action and skip the graceful shutdown. On
        Windows this is a hard kill."""
        if self.proc.returncode is not None or self._cancel_kill is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            if sys.platform == "win32":
                self.proc.terminate()
            else:
                self.proc.send_signal(signal.SIGTERM)
        self._cancel_kill = self._loop.call_later(
            CANCEL_GRACE_S if grace is None else grace, self._kill
        )

    async def wait_exit(self, grace: float) -> bool:
        """Waits for the CLI to exit. Returns whether this wait had to kill it."""
        if self.proc.returncode is not None:
            return False
        forced = False
        if self._reap_deadline is None:
            done, _ = await asyncio.wait({self._exit_task}, timeout=grace)
            if done:
                self._exit_task.result()
                return False
            if self.proc.returncode is not None:
                return False
            forced = self._kill()
        assert self._reap_deadline is not None
        remaining = max(0.0, self._reap_deadline - self._loop.time())
        done, _ = await asyncio.wait({self._exit_task}, timeout=remaining)
        # The process watcher can still be between polls when the OS reports the exit.
        if self.proc.returncode is not None:
            return forced
        if not done:
            raise asyncio.TimeoutError
        self._exit_task.result()
        return forced

    @property
    def interrupted(self) -> bool:
        return self._cancel_kill is not None

    async def shutdown(self, grace: float | None = None) -> None:
        """Interrupts a live CLI, then kills it after ``grace`` seconds (``CANCEL_GRACE_S``)."""
        try:
            if self.proc.returncode is None:
                self.interrupt(grace)
                await self.wait_exit(CANCEL_GRACE_S if grace is None else grace)
            await self.finish_stderr()
        finally:
            # Close the pipes now, while the loop is alive; asyncio has no public API for this.
            transport = getattr(self.proc, "_transport", None)
            if transport is not None:
                transport.close()
            if self._cancel_kill is not None:
                self._cancel_kill.cancel()
            for task in (self._exit_task, self._stderr_task):
                task.cancel()
            await asyncio.gather(self._exit_task, self._stderr_task, return_exceptions=True)


class Thread:
    """A conversation with the Agent."""

    def __init__(self, host: ThreadHost, options: ThreadOptions, thread_id: str | None) -> None:
        self._host = host
        self._options = options
        self._session_id = thread_id
        self._busy = False
        self._current: StreamedTurn | None = None

    @property
    def id(self) -> str | None:
        """Session id. Available after the first event of the first Turn, even if it fails."""
        return self._session_id

    async def run(self, input: str, options: RunOptions | None = None) -> Turn:
        """Runs one Turn. Returns only when it succeeds; otherwise raises an ``MCodeError``."""
        state: dict[str, Any] = {}
        result: ExecResult | None = None
        streamed = await self._start(input, options or RunOptions(), state)
        async with streamed:
            async for event in streamed:
                if event["type"] == "exec.completed" and "result" in event:
                    result = event["result"]
        if result is None:
            raise MCodeProtocolError("mcode finished without exec.completed.")
        acc: ItemAccumulator = state["items"]
        items = acc.items()
        if result["status"] != "succeeded":
            raise error_for_result(
                result, items, exit_code=state.get("exit_code"), stderr=state.get("stderr", "")
            )
        duration_ms = result.get("durationMs")
        if not isinstance(duration_ms, int) or isinstance(duration_ms, bool):
            raise MCodeProtocolError(
                "mcode exec.completed result has no valid durationMs.",
                exit_code=state.get("exit_code"),
                stderr=state.get("stderr", ""),
                session_id=result["sessionId"],
                result=result,
                items=items,
            )
        output = result.get("output")
        final = output if isinstance(output, str) else "" if output is None else json.dumps(output)
        return Turn(
            final_response=final,
            items=items,
            session_id=result["sessionId"],
            turn_id=result["turnId"],
            duration_ms=duration_ms,
            result=result,
            usage=result.get("usage"),
            model=result.get("model"),
        )

    async def run_streamed(self, input: str, options: RunOptions | None = None) -> StreamedTurn:
        """Runs one Turn and yields CLI events as they arrive. ``turn.failed`` is an ordinary
        event; iteration raises only for process or protocol failures."""
        return await self._start(input, options or RunOptions(), {})

    async def _start(self, input: str, options: RunOptions, state: dict[str, Any]) -> StreamedTurn:
        if self._busy and self._current is not None:
            # The previous Turn's loop was left early; let its CLI finish shutting down first.
            await self._current._wait_closing()
        if self._busy:
            raise ThreadBusyError(self._session_id)
        if not isinstance(input, str):
            raise TypeError("input must be a string.")
        validate_run_options(options)
        self._busy = True
        temp_dir: str | None = None
        try:
            cli = await self._host.prepare_cli()
            prompt_files: dict[str, str] = {}
            if self._options.system_prompt is not None or (
                self._options.append_system_prompt is not None
            ):
                temp_dir = tempfile.mkdtemp(prefix="mcode-sdk-")
                for key, text in (
                    ("system_prompt_file", self._options.system_prompt),
                    ("append_system_prompt_file", self._options.append_system_prompt),
                ):
                    if text is not None:
                        path = os.path.join(temp_dir, key.replace("_file", "") + ".txt")
                        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                        with os.fdopen(fd, "w", encoding="utf-8") as fh:
                            fh.write(text)
                        prompt_files[key] = path
            args = build_exec_args(
                thread=self._options,
                session_id=self._session_id,
                run=options,
                config_path=self._host.config_path,
                **prompt_files,
            )
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cli.command(args),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=self._host.child_env(),
                    limit=_STDOUT_LINE_LIMIT,
                )
            except OSError as error:
                raise MCodeNotFoundError(f"Could not start mcode at {cli.path}: {error}") from error
        except BaseException:
            self._release(temp_dir)
            raise
        child = _Exec(proc)

        async def finalize() -> None:
            try:
                with contextlib.suppress(Exception):
                    await child.shutdown()
            finally:
                self._release(temp_dir)

        def remember_session(event: ThreadEvent) -> None:
            if self._session_id is None:
                self._session_id = event["sessionId"]

        events = self._events(child, input, options, state)
        streamed = StreamedTurn(events, child.interrupt, finalize, on_event=remember_session)
        self._current = streamed
        return streamed

    async def _events(
        self,
        child: _Exec,
        prompt: str,
        options: RunOptions,
        state: dict[str, Any],
    ) -> AsyncIterator[ThreadEvent]:
        items = ItemAccumulator()
        state["items"] = items
        completed = False
        backstop: asyncio.TimerHandle | None = None
        if options.timeout_ms is not None:
            delay = options.timeout_ms / 1000 + BACKSTOP_EXTRA_S
            backstop = asyncio.get_running_loop().call_later(delay, child.kill_for_timeout)
        try:
            assert child.proc.stdin is not None and child.proc.stdout is not None
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                child.proc.stdin.write(json.dumps({"prompt": prompt}).encode("utf-8"))
                await child.proc.stdin.drain()
                child.proc.stdin.close()
            line_no = 0
            while True:
                try:
                    raw = await child.read_line()
                except ValueError as error:
                    raise MCodeProtocolError("mcode stdout line exceeds the size limit.") from error
                if not raw:
                    break
                line_no += 1
                try:
                    event = parse_event_line(raw.decode("utf-8", "replace"))
                except MCodeError as error:
                    error.stderr = child.stderr_tail
                    raise
                if event is None:
                    continue
                if event["type"] == "exec.completed":
                    completed = True
                if items.apply(event):
                    yield event
                if completed:
                    # exec.completed is terminal; anything the CLI prints afterwards is ignored.
                    break
            forced = await child.wait_exit(TERMINATE_GRACE_S)
            await child.finish_stderr()
            state["exit_code"] = child.proc.returncode
            state["stderr"] = child.stderr_tail
            if forced and not completed and not child.interrupted:
                raise MCodeRunError(
                    "mcode stdout closed before exec.completed and the process did not exit.",
                    status="failed",
                    exit_code=child.proc.returncode,
                    stderr=child.stderr_tail,
                    session_id=self._session_id,
                    items=items.items(),
                )
            if not completed:
                raise error_for_exit(
                    exit_code=child.proc.returncode,
                    stderr=child.stderr_tail,
                    items=items.items(),
                    session_id=self._session_id,
                    timed_out=child.backstop_fired,
                )
        except asyncio.TimeoutError as error:
            raise MCodeRunError(
                "mcode did not exit after being killed.",
                status="failed",
                exit_code=child.proc.returncode,
                stderr=child.stderr_tail,
                session_id=self._session_id,
                items=items.items(),
            ) from error
        finally:
            if backstop is not None:
                backstop.cancel()

    def _release(self, temp_dir: str | None) -> None:
        self._current = None
        self._busy = False
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)


__all__ = ["StreamedTurn", "Thread", "ThreadHost"]
