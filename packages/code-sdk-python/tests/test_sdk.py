from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import os
import pickle
import signal
import sys
import time
from pathlib import Path
from typing import Any, cast

import pytest

import minimax_code.thread as thread_module
from minimax_code import (
    AgentMessageItem,
    MCode,
    MCodeAbortError,
    MCodeError,
    MCodeInvocationError,
    MCodeNotFoundError,
    MCodeOptions,
    MCodeProtocolError,
    MCodeRunError,
    MCodeVersionError,
    RunOptions,
    SyncMCode,
    ThreadBusyError,
    ThreadOptions,
    ToolCallItem,
)
from minimax_code._cli import ResolvedCli


def calls(env: dict[str, str]) -> list[dict[str, Any]]:
    text = Path(env["FAKE_MCODE_RECORD"]).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


@pytest.fixture
def turn_children(monkeypatch: pytest.MonkeyPatch) -> list[asyncio.subprocess.Process]:
    children: list[asyncio.subprocess.Process] = []

    class TrackedExec(thread_module._Exec):
        def __init__(self, proc: asyncio.subprocess.Process) -> None:
            super().__init__(proc)
            children.append(proc)

    monkeypatch.setattr(thread_module, "_Exec", TrackedExec)
    return children


def _python_cli_thread(script: str, *script_args: str) -> thread_module.Thread:
    class PythonCli(ResolvedCli):
        def command(self, args: list[str]) -> list[str]:
            return [sys.executable, "-c", script, *script_args]

    async def cli() -> ResolvedCli:
        return PythonCli(sys.executable)

    host = thread_module.ThreadHost(config_path=None, child_env=os.environ.copy, prepare_cli=cli)
    return thread_module.Thread(host, ThreadOptions(), None)


async def test_run_returns_turn_and_builds_args(fake_env: dict[str, str], tmp_path: Path) -> None:
    client = MCode(MCodeOptions(env=fake_env, data_dir=str(tmp_path / "data")))
    thread = client.start_thread(
        ThreadOptions(cwd=str(tmp_path), model="minimax/MiniMax-M3", permission="full")
    )
    turn = await thread.run("hi", RunOptions(timeout_ms=1000, max_steps=3, files=["a.txt"]))
    assert turn.final_response == "Hello: hi"
    assert turn.session_id == "sess-new" and thread.id == "sess-new"
    assert turn.usage == {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5}
    assert turn.items == [
        AgentMessageItem(id="m1", text="Hello: hi"),
        ToolCallItem(id="t1", tool_call={"id": "t1", "name": "bash", "status": 2}),
    ]
    (call,) = calls(fake_env)
    assert call["prompt"] == "hi"
    assert call["args"] == [
        "exec",
        "--output-format=stream-json",
        "--input=-",
        "--input-format=json",
        f"--cwd={tmp_path}",
        "--model=minimax/MiniMax-M3",
        "--permission=full",
        "--file=a.txt",
        "--timeout=1000ms",
        "--max-steps=3",
    ]


async def test_multi_turn_and_resume_use_session(fake_env: dict[str, str]) -> None:
    client = MCode(MCodeOptions(env=fake_env))
    thread = client.start_thread()
    await thread.run("one")
    await thread.run("two")
    resumed = client.resume_thread("sess-old")
    await resumed.run("three")
    args = [c["args"] for c in calls(fake_env)]
    assert not any(a.startswith("--session") for a in args[0])
    assert "--session=sess-new" in args[1]
    assert "--session=sess-old" in args[2]


async def test_system_prompt_files_are_written_and_removed(fake_env: dict[str, str]) -> None:
    thread = MCode(MCodeOptions(env=fake_env)).start_thread(
        ThreadOptions(system_prompt="be brief", append_system_prompt="extra")
    )
    await thread.run("x")
    args: list[str] = calls(fake_env)[0]["args"]
    paths = [a.split("=", 1)[1] for a in args if "system-prompt-file" in a]
    assert len(paths) == 2
    assert all(not Path(p).exists() for p in paths)


async def test_run_streamed_yields_events_and_dedupes(
    fake_env: dict[str, str],
    turn_children: list[asyncio.subprocess.Process],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdown = thread_module._Exec.shutdown
    shutdown_calls = 0

    async def count_shutdown(child: thread_module._Exec, grace: float | None = None) -> None:
        nonlocal shutdown_calls
        shutdown_calls += 1
        await shutdown(child, grace)

    monkeypatch.setattr(thread_module._Exec, "shutdown", count_shutdown)
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    streamed = await thread.run_streamed("hi")
    types = [event["type"] async for event in streamed]
    assert types[0] == "exec.started" and types[-1] == "exec.completed"
    assert "future.event" in types  # unknown events pass through
    assert types.count("item.updated") == 2  # one text delta + one tool snapshot
    assert turn_children[0].returncode == 0
    assert shutdown_calls == 1
    with pytest.raises(StopAsyncIteration):
        await anext(streamed.events)
    assert (await thread.run("again")).final_response == "Hello: again"


async def test_failed_turn_raises_run_error(fake_env: dict[str, str]) -> None:
    fake_env["FAKE_MCODE_SCENARIO"] = "failed"
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    with pytest.raises(MCodeRunError) as info:
        await thread.run("x")
    assert info.value.status == "failed" and info.value.category == "runtime"
    assert "model unavailable" in str(info.value)
    assert info.value.exit_code == 4
    assert thread.id == "sess-new"


@pytest.mark.parametrize(
    ("scenario", "error", "text"),
    [
        ("invocation", MCodeInvocationError, "--model is invalid"),
        ("crash", MCodeRunError, "boom: internal failure"),
        ("garbage", MCodeProtocolError, "not JSON"),
    ],
)
async def test_process_failures(
    fake_env: dict[str, str], scenario: str, error: type[Exception], text: str
) -> None:
    fake_env["FAKE_MCODE_SCENARIO"] = scenario
    with pytest.raises(error, match=text):
        await MCode(MCodeOptions(env=fake_env)).start_thread().run("x")


async def test_missing_cli(tmp_path: Path) -> None:
    client = MCode(MCodeOptions(env={"PATH": str(tmp_path)}))
    with pytest.raises(MCodeNotFoundError, match="Could not find the mcode CLI"):
        await client.start_thread().run("x")
    bad = MCode(MCodeOptions(bin=str(tmp_path / "nope"), env={}))
    with pytest.raises(MCodeNotFoundError, match="does not exist"):
        await bad.start_thread().run("x")


async def test_old_cli_is_rejected(fake_env: dict[str, str]) -> None:
    fake_env["FAKE_MCODE_VERSION"] = "0.5.0"
    with pytest.raises(MCodeVersionError, match="older than the minimum"):
        await MCode(MCodeOptions(env=fake_env)).start_thread().run("x")


async def test_cancel_via_stream_and_task(fake_env: dict[str, str]) -> None:
    fake_env["FAKE_MCODE_SCENARIO"] = "slow"
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    streamed = await thread.run_streamed("x")
    seen = []
    async for event in streamed:
        seen.append(event["type"])
        if event["type"] == "future.event":
            streamed.cancel()
    assert seen[-2:] == ["turn.failed", "exec.completed"]

    task = asyncio.create_task(thread.run("y"))
    await asyncio.sleep(0.5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The Thread is free again after cancellation; a CLI-reported cancel raises MCodeAbortError.
    run = asyncio.create_task(thread.run("z"))
    await asyncio.sleep(0.5)
    with pytest.raises(MCodeAbortError):
        await asyncio.gather(run, _interrupt_children())


async def _interrupt_children() -> None:
    proc = await asyncio.create_subprocess_exec("pkill", "-INT", "-f", "fake_mcode.py")
    await proc.wait()


async def test_break_releases_thread(fake_env: dict[str, str]) -> None:
    fake_env["FAKE_MCODE_SCENARIO"] = "slow"
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    async with await thread.run_streamed("x") as streamed:
        async for _event in streamed:
            break
    fake_env["FAKE_MCODE_SCENARIO"] = "ok"
    assert (await thread.run("again")).final_response == "Hello: again"


async def test_break_without_aclose_stops_cli_and_frees_thread(
    fake_env: dict[str, str], turn_children: list[asyncio.subprocess.Process]
) -> None:
    fake_env["FAKE_MCODE_SCENARIO"] = "slow"
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    streamed = await thread.run_streamed("x")
    async for _event in streamed:
        break  # no async with, no aclose(): the SDK must still stop the CLI
    fake_env["FAKE_MCODE_SCENARIO"] = "ok"
    # The next Turn waits for the abandoned one instead of raising ThreadBusyError.
    assert (await thread.run("again")).final_response == "Hello: again"
    assert turn_children[0].returncode is not None
    with pytest.raises(StopAsyncIteration):
        await streamed.events.__anext__()  # the abandoned stream was closed


async def test_exception_in_loop_body_stops_cli_and_frees_thread(fake_env: dict[str, str]) -> None:
    fake_env["FAKE_MCODE_SCENARIO"] = "slow"
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    streamed = await thread.run_streamed("x")
    with pytest.raises(RuntimeError, match="user code failed"):
        async for _event in streamed:
            raise RuntimeError("user code failed")
    fake_env["FAKE_MCODE_SCENARIO"] = "ok"
    assert (await thread.run("again")).final_response == "Hello: again"


async def test_timeout_backstop_raises_timeout_error(
    fake_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("minimax_code.thread.BACKSTOP_EXTRA_S", 0.3)
    fake_env["FAKE_MCODE_SCENARIO"] = "hang"
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    with pytest.raises(MCodeRunError, match="exceeded timeout_ms") as info:
        await thread.run("x", RunOptions(timeout_ms=100))
    assert info.value.status == "timeout"
    assert info.value.exit_code is not None and info.value.exit_code < 0


@pytest.mark.parametrize(
    ("scenario", "error", "text"),
    [
        ("no_duration", MCodeProtocolError, "durationMs"),
        ("error_no_message", MCodeRunError, "status failed"),
    ],
)
async def test_incomplete_results_raise_sdk_errors(
    fake_env: dict[str, str], scenario: str, error: type[MCodeError], text: str
) -> None:
    fake_env["FAKE_MCODE_SCENARIO"] = scenario
    with pytest.raises(error, match=text):
        await MCode(MCodeOptions(env=fake_env)).start_thread().run("x")


def test_errors_survive_pickling() -> None:
    run = MCodeRunError(
        "run failed", status="failed", category="runtime", exit_code=4, session_id="s1"
    )
    clone = pickle.loads(pickle.dumps(run))
    assert type(clone) is MCodeRunError and str(clone) == "run failed"
    assert (clone.status, clone.category, clone.exit_code, clone.session_id) == (
        "failed",
        "runtime",
        4,
        "s1",
    )
    busy = pickle.loads(pickle.dumps(ThreadBusyError("s1")))
    assert type(busy) is ThreadBusyError
    assert str(busy) == "Thread s1 already has a Turn in progress."
    abort = pickle.loads(pickle.dumps(MCodeAbortError("stopped", stderr="tail")))
    assert type(abort) is MCodeAbortError and abort.stderr == "tail"


def test_options_repr_hides_env_values() -> None:
    options = MCodeOptions(bin="/bin/mcode", env={"MINIMAX_API_KEY": "sk-SECRET-123"})
    text = repr(options)
    assert "sk-SECRET-123" not in text
    assert "MINIMAX_API_KEY" in text and "/bin/mcode" in text
    assert "None" in repr(MCodeOptions())


async def test_busy_thread(fake_env: dict[str, str]) -> None:
    fake_env["FAKE_MCODE_SCENARIO"] = "slow"
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    streamed = await thread.run_streamed("x")
    with pytest.raises(ThreadBusyError):
        await thread.run_streamed("y")
    await streamed.aclose()


async def test_stream_close_before_first_read(
    fake_env: dict[str, str], turn_children: list[asyncio.subprocess.Process]
) -> None:
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    streamed = await thread.run_streamed("unused")
    await asyncio.wait_for(streamed.events.aclose(), timeout=5)
    assert turn_children[0].returncode is not None
    with pytest.raises(StopAsyncIteration):
        await anext(streamed.events)
    assert (await thread.run("again")).final_response == "Hello: again"


@pytest.mark.parametrize("direct", [True, False], ids=["events", "wrapper"])
@pytest.mark.parametrize("cancel_reader", [False, True], ids=["close", "cancel-reader"])
async def test_stream_shutdown_during_pending_read(
    fake_env: dict[str, str],
    turn_children: list[asyncio.subprocess.Process],
    monkeypatch: pytest.MonkeyPatch,
    direct: bool,
    cancel_reader: bool,
) -> None:
    entered = asyncio.Event()
    blocked = asyncio.Event()
    read_line = thread_module._Exec.read_line

    async def hold_first_read(child: thread_module._Exec) -> bytes:
        if not entered.is_set():
            entered.set()
            await blocked.wait()
        return await read_line(child)

    monkeypatch.setattr(thread_module._Exec, "read_line", hold_first_read)
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    async with await thread.run_streamed("x") as streamed:
        wrapper = aiter(streamed)
        reader, other = (streamed.events, wrapper) if direct else (wrapper, streamed.events)
        pending = asyncio.ensure_future(anext(reader))
        await asyncio.wait_for(entered.wait(), timeout=5)
        with pytest.raises(RuntimeError, match="Another read is already pending"):
            await asyncio.wait_for(anext(other), timeout=1)
        assert not pending.done()
        with pytest.raises(ThreadBusyError):
            await asyncio.wait_for(thread.run_streamed("concurrent"), timeout=1)
        if cancel_reader:
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(pending, timeout=5)
        else:
            await asyncio.wait_for(streamed.aclose(), timeout=5)
            with pytest.raises(StopAsyncIteration):
                await asyncio.wait_for(pending, timeout=5)
        assert turn_children[0].returncode is not None
        with pytest.raises(StopAsyncIteration):
            await anext(streamed.events)
        assert (await thread.run("again")).final_response == "Hello: again"


async def test_stream_same_wrapper_can_resume_and_be_abandoned_after_rejected_read(
    fake_env: dict[str, str],
    turn_children: list[asyncio.subprocess.Process],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release = asyncio.Event(), asyncio.Event()
    read_line = thread_module._Exec.read_line

    async def hold_first_read(child: thread_module._Exec) -> bytes:
        entered.set()
        await release.wait()
        return await read_line(child)

    monkeypatch.setattr(thread_module._Exec, "read_line", hold_first_read)
    monkeypatch.setattr(thread_module, "CANCEL_GRACE_S", 0.05)
    fake_env["FAKE_MCODE_SCENARIO"] = "hang"
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    streamed = await thread.run_streamed("x")
    wrapper = aiter(streamed)
    pending = asyncio.ensure_future(anext(wrapper))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        with pytest.raises(RuntimeError, match="Another read is already pending"):
            await asyncio.wait_for(anext(wrapper), timeout=1)
        assert not pending.done()
        release.set()
        first = await asyncio.wait_for(pending, timeout=5)
        assert first["type"] == "exec.started"
        second = await asyncio.wait_for(anext(wrapper), timeout=5)
        assert second["type"] == "session.started"
        assert turn_children[0].returncode is None
        del wrapper
        gc.collect()  # The rejected read's traceback can retain the wrapper in a cycle.
        fake_env["FAKE_MCODE_SCENARIO"] = "ok"
        turn = await asyncio.wait_for(thread.run("again"), timeout=5)
        assert turn.final_response == "Hello: again"
        assert turn_children[0].returncode is not None
        with pytest.raises(StopAsyncIteration):
            await anext(streamed.events)
    finally:
        release.set()
        await asyncio.wait_for(streamed.aclose(), timeout=5)
        await asyncio.gather(pending, return_exceptions=True)


async def test_stream_close_discards_read_that_just_received_an_event(
    fake_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, publish, returning = asyncio.Event(), asyncio.Event(), asyncio.Event()
    read_line = thread_module._Exec.read_line

    async def gated_read(child: thread_module._Exec) -> bytes:
        raw = await read_line(child)
        assert raw
        entered.set()
        await publish.wait()
        returning.set()
        return raw

    monkeypatch.setattr(thread_module._Exec, "read_line", gated_read)
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    async with await thread.run_streamed("x") as streamed:
        pending = asyncio.create_task(anext(streamed.events))
        await asyncio.wait_for(entered.wait(), timeout=5)
        publish.set()
        # This waiter wakes before the reader can take the completed task's result.
        await returning.wait()
        await streamed.aclose()
        with pytest.raises(StopAsyncIteration):
            await pending


async def test_stream_close_releases_thread_while_reader_teardown_is_stalled(
    fake_env: dict[str, str],
    turn_children: list[asyncio.subprocess.Process],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, teardown, release, returning = (asyncio.Event() for _ in range(4))
    read_line = thread_module._Exec.read_line

    async def stall_reader_teardown(child: thread_module._Exec) -> bytes:
        raw = await read_line(child)
        if child.proc is not turn_children[0]:
            return raw
        assert raw
        entered.set()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.Future()
        teardown.set()
        while not release.is_set():
            with contextlib.suppress(asyncio.CancelledError):
                await release.wait()
        returning.set()
        return raw

    monkeypatch.setattr(thread_module._Exec, "read_line", stall_reader_teardown)
    monkeypatch.setattr(thread_module, "_ITERATOR_CLOSE_S", 0.05)
    monkeypatch.setattr(thread_module, "CANCEL_GRACE_S", 0.05)
    fake_env["FAKE_MCODE_SCENARIO"] = "hang"
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    streamed = await thread.run_streamed("x")
    pending = asyncio.create_task(anext(streamed.events))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert turn_children[0].returncode is None and thread.id is None
        await asyncio.wait_for(streamed.aclose(), timeout=1)
        assert teardown.is_set() and not returning.is_set()
        assert turn_children[0].returncode is not None

        fake_env["FAKE_MCODE_SCENARIO"] = "ok"
        async with await asyncio.wait_for(thread.run_streamed("again"), timeout=5) as next_turn:
            release.set()
            await asyncio.wait_for(returning.wait(), timeout=5)
            with pytest.raises(StopAsyncIteration):
                await asyncio.wait_for(pending, timeout=5)
            assert thread.id is None
            assert (await anext(next_turn.events))["type"] == "exec.started"
            assert thread.id == "sess-new"
            with pytest.raises(ThreadBusyError):
                await thread.run_streamed("concurrent")
    finally:
        release.set()
        await asyncio.wait_for(streamed.aclose(), timeout=5)
        await asyncio.gather(pending, return_exceptions=True)


async def test_stream_concurrent_close_survives_cancelled_waiter(
    fake_env: dict[str, str],
    turn_children: list[asyncio.subprocess.Process],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, finish, second_entered = asyncio.Event(), asyncio.Event(), asyncio.Event()
    shutdown = thread_module._Exec.shutdown
    close_calls = 0

    async def gated_shutdown(child: thread_module._Exec, grace: float | None = None) -> None:
        nonlocal close_calls
        if child.proc is turn_children[0]:
            close_calls += 1
            entered.set()
            await finish.wait()
        await shutdown(child, grace)

    monkeypatch.setattr(thread_module._Exec, "shutdown", gated_shutdown)
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    streamed = await thread.run_streamed("x")

    async def second_close() -> None:
        second_entered.set()
        await streamed.aclose()

    first = asyncio.create_task(streamed.aclose())
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        second = asyncio.create_task(second_close())
        await asyncio.wait_for(second_entered.wait(), timeout=5)
        assert not second.done()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert not second.done()
    finally:
        finish.set()
    await asyncio.wait_for(second, timeout=5)
    assert close_calls == 1
    assert turn_children[0].returncode is not None

    # Closing the old stream again must not release the next one.
    async with await thread.run_streamed("again"):
        await streamed.aclose()
        with pytest.raises(ThreadBusyError):
            await thread.run_streamed("concurrent")


async def test_stream_close_survives_cancelled_stderr_waiter(
    fake_env: dict[str, str],
    turn_children: list[asyncio.subprocess.Process],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waiting = asyncio.Event()
    finish_stderr = thread_module._Exec.finish_stderr

    async def hold_stderr_open(child: thread_module._Exec) -> None:
        await asyncio.Future()

    async def observe_stderr_wait(child: thread_module._Exec) -> None:
        waiting.set()
        await finish_stderr(child)

    monkeypatch.setattr(thread_module._Exec, "_drain_stderr", hold_stderr_open)
    monkeypatch.setattr(thread_module._Exec, "finish_stderr", observe_stderr_wait)
    monkeypatch.setattr(thread_module, "EXIT_DRAIN_S", 0.2)
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    async with await thread.run_streamed("x") as streamed:
        async for event in streamed.events:
            if event["type"] == "exec.completed":
                break
        pending = asyncio.create_task(anext(streamed.events))
        try:
            await asyncio.wait_for(waiting.wait(), timeout=5)
            assert not pending.done() and turn_children[0].returncode == 0
            await asyncio.wait_for(streamed.aclose(), timeout=5)
            with pytest.raises(StopAsyncIteration):
                await asyncio.wait_for(pending, timeout=5)
            await (await thread.run_streamed("again")).aclose()
        finally:
            await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX signals and inherited pipes")
async def test_stream_close_reaps_stubborn_child_with_inherited_pipes(
    tmp_path: Path,
    turn_children: list[asyncio.subprocess.Process],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = """\
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.stdin.read()
signal.signal(signal.SIGTERM, signal.SIG_IGN)
holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
Path(sys.argv[1]).write_text(str(holder.pid), encoding="utf-8")
print(json.dumps({
    "schemaVersion": 1, "type": "exec.started", "sequence": 1, "timestampMs": 0,
    "runId": "r1", "sessionId": "s1", "turnId": "t1",
}), flush=True)
time.sleep(30)
"""
    pid_file = tmp_path / "pipe-holder.pid"

    entered = asyncio.Event()
    read_line = thread_module._Exec.read_line

    async def track_read(child: thread_module._Exec) -> bytes:
        entered.set()
        return await read_line(child)

    monkeypatch.setattr(thread_module._Exec, "read_line", track_read)
    monkeypatch.setattr(thread_module, "CANCEL_GRACE_S", 0.05)
    monkeypatch.setattr(thread_module, "EXIT_DRAIN_S", 0.05)
    thread = _python_cli_thread(script, str(pid_file))
    streamed = await thread.run_streamed("x")
    try:
        assert (await asyncio.wait_for(anext(streamed.events), timeout=5))["type"] == "exec.started"
        holder_pid = int(pid_file.read_text(encoding="utf-8"))
        entered.clear()
        pending = asyncio.create_task(anext(streamed.events))
        await asyncio.wait_for(entered.wait(), timeout=5)
        await asyncio.wait_for(streamed.aclose(), timeout=5)
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(pending, timeout=5)
        (proc,) = turn_children
        assert proc.returncode == -signal.SIGKILL
        assert proc.stdout is not None and proc.stdout.at_eof()
        assert proc.stderr is not None and proc.stderr.at_eof()
        os.kill(holder_pid, 0)  # The inherited pipes were still held open by a living descendant.
    finally:
        if pid_file.exists():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid_file.read_text(encoding="utf-8")), signal.SIGKILL)
        if turn_children[0].returncode is None:
            with contextlib.suppress(ProcessLookupError):
                turn_children[0].kill()
        await streamed.aclose()


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX pipe inheritance")
async def test_stream_drain_expires_with_continuously_writing_descendant(
    tmp_path: Path,
    turn_children: list[asyncio.subprocess.Process],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writer = """\
import os
import sys
import time

payload = (sys.argv[1] + chr(10)).encode() * 256
ready = int(sys.argv[2])
try:
    os.write(1, payload)
    os.write(ready, b"x")
    os.close(ready)
    while True:
        os.write(1, payload)
except BrokenPipeError:
    time.sleep(30)
"""
    launcher = """\
import json
import os
import subprocess
import sys
from pathlib import Path

sys.stdin.read()
event = {
    "schemaVersion": 1, "type": "exec.started", "sequence": 1, "timestampMs": 0,
    "runId": "r1", "sessionId": "s1", "turnId": "t1",
}
print(json.dumps(event), flush=True)
event.update(type="future.event", sequence=2)
read_fd, write_fd = os.pipe()
writer = subprocess.Popen(
    [sys.executable, "-c", sys.argv[2], json.dumps(event), str(write_fd)],
    stderr=subprocess.DEVNULL, pass_fds=(write_fd,),
)
Path(sys.argv[1]).write_text(str(writer.pid), encoding="utf-8")
os.close(write_fd)
assert os.read(read_fd, 1) == b"x"
sys.exit(4)
"""
    pid_file = tmp_path / "pipe-writer.pid"
    monkeypatch.setattr(thread_module, "EXIT_DRAIN_S", 0.2)
    monkeypatch.setattr(thread_module, "_STDOUT_LINE_LIMIT", 64 * 1024)
    thread = _python_cli_thread(launcher, str(pid_file), writer)
    async with await thread.run_streamed("x") as streamed:
        proc = turn_children[0]

        async def wait_for_reap() -> None:
            while proc.returncode is None:
                await asyncio.sleep(0.01)

        reader = aiter(streamed)
        try:
            first = await asyncio.wait_for(anext(reader), timeout=5)
            assert first["type"] == "exec.started"
            # The launcher exits only after the writer has buffered events in inherited stdout.
            await asyncio.wait_for(wait_for_reap(), timeout=5)
            assert proc.returncode == 4

            async def consume() -> None:
                async for event in reader:
                    assert event["type"] == "future.event"

            with pytest.raises(MCodeRunError) as info:
                await asyncio.wait_for(consume(), timeout=2)
            assert info.value.exit_code == 4
            os.kill(int(pid_file.read_text(encoding="utf-8")), 0)
        finally:
            if pid_file.exists():
                with contextlib.suppress(ProcessLookupError):
                    os.kill(int(pid_file.read_text(encoding="utf-8")), signal.SIGKILL)


def _stubborn_cli_thread(*, close_stdout: bool) -> thread_module.Thread:
    script = """\
import json
import os
import signal
import sys
import time

sys.stdin.read()
signal.signal(signal.SIGTERM, signal.SIG_IGN)
print(json.dumps({
    "schemaVersion": 1, "type": "exec.started", "sequence": 1, "timestampMs": 0,
    "runId": "r1", "sessionId": "s1", "turnId": "t1",
}), flush=True)
if sys.argv[1] == "eof":
    print("stdout closed early", file=sys.stderr, flush=True)
    os.close(sys.stdout.fileno())
time.sleep(30)
"""
    return _python_cli_thread(script, "eof" if close_stdout else "open")


@pytest.mark.skipif(sys.platform == "win32", reason="requires a CLI that can ignore SIGTERM")
async def test_stream_cancel_escalates_without_a_reader(
    turn_children: list[asyncio.subprocess.Process], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(thread_module, "CANCEL_GRACE_S", 0.05)
    thread = _stubborn_cli_thread(close_stdout=False)
    async with await thread.run_streamed("x") as streamed:
        first = await asyncio.wait_for(anext(streamed.events), timeout=5)
        assert first["type"] == "exec.started"
        proc = turn_children[0]
        streamed.cancel()
        assert await asyncio.wait_for(proc.wait(), timeout=1) == -signal.SIGKILL
        with pytest.raises(MCodeAbortError) as info:
            await asyncio.wait_for(anext(streamed.events), timeout=5)
        assert info.value.exit_code == -signal.SIGKILL
        await (await thread.run_streamed("again")).aclose()


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX signals")
async def test_stream_eof_without_terminal_event_bounds_exit_wait(
    turn_children: list[asyncio.subprocess.Process], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(thread_module, "CANCEL_GRACE_S", 0.05)
    monkeypatch.setattr(thread_module, "TERMINATE_GRACE_S", 0.05)
    thread = _stubborn_cli_thread(close_stdout=True)
    async with await thread.run_streamed("x") as streamed:
        first = await asyncio.wait_for(anext(streamed.events), timeout=5)
        assert first["type"] == "exec.started"
        with pytest.raises(MCodeRunError, match=r"stdout closed before exec\.completed") as info:
            await asyncio.wait_for(anext(streamed.events), timeout=1)
        assert info.value.stderr.strip() == "stdout closed early"
        assert info.value.session_id == "s1"
        assert info.value.exit_code == turn_children[0].returncode == -signal.SIGKILL
        await (await thread.run_streamed("again")).aclose()


async def test_stream_post_kill_reap_timeout_raises_sdk_error(
    fake_env: dict[str, str],
    turn_children: list[asyncio.subprocess.Process],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    returncode: property = vars(asyncio.subprocess.Process)["returncode"]
    hide_first_exit = True

    def observed_returncode(proc: asyncio.subprocess.Process) -> int | None:
        if hide_first_exit and turn_children and proc is turn_children[0]:
            return None
        return cast(int | None, returncode.__get__(proc))

    monkeypatch.setattr(asyncio.subprocess.Process, "returncode", property(observed_returncode))
    monkeypatch.setattr(thread_module, "TERMINATE_GRACE_S", 0.05)
    monkeypatch.setattr(thread_module, "_KILL_REAP_S", 0.05)
    monkeypatch.setattr(thread_module, "CANCEL_GRACE_S", 0.05)
    fake_env["FAKE_MCODE_SCENARIO"] = "linger"
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    async with await thread.run_streamed("x") as streamed:
        with pytest.raises(MCodeRunError, match="did not exit after being killed") as info:
            await asyncio.wait_for(_consume_events(streamed), timeout=5)
        assert isinstance(info.value.__cause__, asyncio.TimeoutError)
        assert info.value.session_id == "sess-new"
        assert info.value.exit_code is None
        hide_first_exit = False
        assert await asyncio.wait_for(turn_children[0].wait(), timeout=5) == -signal.SIGKILL
        fake_env["FAKE_MCODE_SCENARIO"] = "ok"
        assert (await thread.run("again")).final_response == "Hello: again"


async def _consume_events(streamed: thread_module.StreamedTurn) -> None:
    async for _ in streamed:
        pass


def test_option_validation() -> None:
    client = MCode(MCodeOptions(env={}))
    with pytest.raises(MCodeInvocationError):
        client.start_thread(ThreadOptions(permission="ask"))  # type: ignore[arg-type]
    with pytest.raises(MCodeInvocationError):
        client.resume_thread("s", ThreadOptions(mode="lightweight"))
    with pytest.raises(MCodeInvocationError):
        client.resume_thread("  ")


def test_sync_client(fake_env: dict[str, str]) -> None:
    with SyncMCode(MCodeOptions(env=fake_env)) as client:
        thread = client.start_thread()
        assert thread.run("a").final_response == "Hello: a"
        types = [e["type"] for e in thread.run_streamed("b")]
        assert types[-1] == "exec.completed"
        assert thread.id == "sess-new"


async def test_cancel_uses_sigterm_after_terminal_sigint(
    fake_env: dict[str, str], tmp_path: Path
) -> None:
    # Ctrl+C in a terminal delivers SIGINT to the CLI too. The SDK's own cancel must not send a
    # second SIGINT, which would hit the CLI's default action and skip exec.completed.
    log, pid_file = tmp_path / "cli.log", tmp_path / "cli.pid"
    fake_env.update(
        FAKE_MCODE_SCENARIO="slow",
        FAKE_MCODE_LOG=str(log),
        FAKE_MCODE_PID=str(pid_file),
        FAKE_MCODE_SHUTDOWN_S="0.5",
    )
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    streamed = await thread.run_streamed("x")
    events = streamed.__aiter__()
    await events.__anext__()
    os.kill(int(pid_file.read_text(encoding="utf-8")), signal.SIGINT)
    await asyncio.sleep(0.1)
    await streamed.aclose()
    assert log.read_text(encoding="utf-8").splitlines() == [
        "signal SIGINT",
        "signal SIGTERM",
        "completed",
    ]


def test_cancel_timings_cover_the_cli_shutdown_budget() -> None:
    assert thread_module.CANCEL_GRACE_S >= thread_module.CLI_SHUTDOWN_BUDGET_S == 60
    assert thread_module.BACKSTOP_EXTRA_S >= 90


async def test_completed_turn_does_not_wait_for_grandchild_holding_stdout(
    fake_env: dict[str, str],
) -> None:
    fake_env["FAKE_MCODE_SCENARIO"] = "grandchild"
    started = time.monotonic()
    turn = await MCode(MCodeOptions(env=fake_env)).start_thread().run("x")
    assert turn.final_response == "ok"
    assert time.monotonic() - started < 5


async def test_exit_without_result_does_not_wait_for_grandchild(
    fake_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(thread_module, "EXIT_DRAIN_S", 0.2)
    fake_env["FAKE_MCODE_SCENARIO"] = "grandchild_crash"
    started = time.monotonic()
    with pytest.raises(MCodeRunError):
        await MCode(MCodeOptions(env=fake_env)).start_thread().run("x")
    assert time.monotonic() - started < 5


async def test_cli_lingering_after_exec_completed_is_stopped(
    fake_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(thread_module, "TERMINATE_GRACE_S", 0.3)
    fake_env["FAKE_MCODE_SCENARIO"] = "linger"
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    started = time.monotonic()
    assert (await thread.run("x")).final_response == "ok"
    types = [event["type"] async for event in await thread.run_streamed("y")]
    assert types[-1] == "exec.completed" and "after.completed" not in types
    assert time.monotonic() - started < 5


async def test_thread_cwd_is_pinned_when_the_thread_is_created(
    fake_env: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    (first / "sub").mkdir(parents=True)
    second.mkdir()
    client = MCode(MCodeOptions(env=fake_env))
    monkeypatch.chdir(first)
    default = client.start_thread()
    relative = client.start_thread(ThreadOptions(cwd="sub"))
    monkeypatch.chdir(second)
    await default.run("a")
    await relative.run("b")
    assert [c["args"][4] for c in calls(fake_env)] == [f"--cwd={first}", f"--cwd={first / 'sub'}"]


async def test_readme_streaming_loop_keeps_delta_on_item_started(fake_env: dict[str, str]) -> None:
    # The CLI can put the first (or only) text delta on item.started; the README loop must keep it.
    thread = MCode(MCodeOptions(env=fake_env)).start_thread()
    streamed = await thread.run_streamed("x")
    text = ""
    async for event in streamed:
        item = event.get("item")
        if item and item["type"] == "agent_message":
            text += item.get("contentDelta", "")
    assert text == "Hello"


async def test_sync_client_inside_running_loop_raises_once(fake_env: dict[str, str]) -> None:
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError, match="running event loop"):  # noqa: SIM117
            with SyncMCode(MCodeOptions(env=fake_env)) as client:
                client.start_thread().run("x")
        gc.collect()
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
