"""CLI resolution and version checks with synthetic launchers and local Python children."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
from pathlib import Path
from typing import Any

import pytest

from minimax_code import MCode, MCodeNotFoundError, MCodeOptions, _cli
from minimax_code._cli import ResolvedCli, resolve_cli

NPM_SHIM = """@ECHO off
GOTO start
:find_dp0
SET dp0=%~dp0
EXIT /b
:start
SETLOCAL
CALL :find_dp0

IF EXIST "%dp0%\\node.exe" (
  SET "_prog=%dp0%\\node.exe"
) ELSE (
  SET "_prog=node"
  SET PATHEXT=%PATHEXT:;.JS;=;%
)

endLocal & goto #_undefined_# 2>NUL || title %COMSPEC% & \
"%_prog%"  "%dp0%\\node_modules\\@minimax-ai\\code\\dist\\cli.js" %*
"""

ROOT_LAUNCHER = (
    '@ECHO off\r\nSETLOCAL\r\nSET /P MCODE_RELEASE=<"%~dp0current"\r\n'
    'ECHO(%MCODE_RELEASE%| %SystemRoot%\\System32\\findstr.exe /R /X "[0-9A-Za-z][0-9A-Za-z._-]*" '
    ">NUL || EXIT /B 1\r\n"
    'CALL "%~dp0releases\\%MCODE_RELEASE%\\.mcode-launcher.cmd" %*\r\nEXIT /B %ERRORLEVEL%\r\n'
)


def touch(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def npm_install(root: Path, *, adjacent_node: bool) -> tuple[Path, Path]:
    shim = touch(root / "mcode.cmd", NPM_SHIM)
    entry = touch(root / "node_modules" / "@minimax-ai" / "code" / "dist" / "cli.js")
    if adjacent_node:
        touch(root / "node.exe")
    return shim, entry


def installer_release(root: Path, release: str) -> tuple[Path, Path]:
    node = touch(root / "runtime" / release / "node.exe")
    entry = touch(root / "releases" / release / "dist" / "cli.js")
    touch(
        root / "releases" / release / ".mcode-launcher.cmd",
        f'@ECHO off\r\n"{node}" "%~dp0dist\\cli.js" %*\r\nEXIT /B %ERRORLEVEL%\r\n',
    )
    return node, entry


def test_npm_cmd_shim_runs_its_js_entry_with_path_node(tmp_path: Path) -> None:
    shim, entry = npm_install(tmp_path, adjacent_node=False)
    cli = resolve_cli(str(shim), {}, platform="win32")
    assert cli.path == str(entry) and cli.node is None
    assert cli.command(["--version"])[1:] == [str(entry), "--version"]


def test_npm_cmd_shim_prefers_adjacent_node(tmp_path: Path) -> None:
    shim, entry = npm_install(tmp_path, adjacent_node=True)
    cli = resolve_cli(str(shim), {}, platform="win32")
    assert cli.command(["exec"]) == [str(tmp_path / "node.exe"), str(entry), "exec"]


def test_installer_launcher_follows_the_current_release_on_every_run(tmp_path: Path) -> None:
    launcher = touch(tmp_path / "mcode.cmd", ROOT_LAUNCHER)
    node_a, entry_a = installer_release(tmp_path, "0.7.4")
    node_b, entry_b = installer_release(tmp_path, "0.7.5")
    touch(tmp_path / "current", "0.7.4\r\n")
    cli = resolve_cli(str(launcher), {}, platform="win32")
    assert cli.command(["exec"]) == [str(node_a), str(entry_a), "exec"]
    touch(tmp_path / "current", "0.7.5")  # CLI self-update between Turns
    assert cli.command(["exec"]) == [str(node_b), str(entry_b), "exec"]
    touch(tmp_path / "current", "..\\evil")
    with pytest.raises(MCodeNotFoundError, match="no longer points"):
        cli.command(["exec"])


def test_unknown_batch_file_is_rejected_instead_of_run_through_cmd(tmp_path: Path) -> None:
    launcher = touch(tmp_path / "mcode.bat", "@echo off\r\nsomething-else %*\r\n")
    with pytest.raises(MCodeNotFoundError, match="JS entry"):
        resolve_cli(str(launcher), {}, platform="win32")


def test_windows_shell_shim_and_native_executable(tmp_path: Path) -> None:
    entry = touch(tmp_path / "node_modules" / "@minimax-ai" / "code" / "dist" / "cli.js")
    shim = touch(
        tmp_path / "mcode",
        '#!/bin/sh\nexec node  "$basedir/node_modules/@minimax-ai/code/dist/cli.js" "$@"\n',
    )
    assert resolve_cli(str(shim), {}, platform="win32").path == str(entry)
    native = touch(tmp_path / "mcode.exe")
    assert resolve_cli(str(native), {}, platform="win32").command(["x"]) == [str(native), "x"]


def test_windows_environment_names_are_case_insensitive(tmp_path: Path) -> None:
    shim, entry = npm_install(tmp_path, adjacent_node=False)
    assert resolve_cli(None, {"Mcode_Bin": str(shim)}, platform="win32").path == str(entry)


def test_posix_launchers_run_directly(tmp_path: Path) -> None:
    launcher = touch(tmp_path / "mcode.cmd", NPM_SHIM)
    assert resolve_cli(str(launcher), {}, platform="linux").command(["x"]) == [str(launcher), "x"]


@pytest.mark.parametrize(
    "interruption",
    [
        "timeout",
        "spawn",
        "io",
        pytest.param(
            "ignore-term-with-descendant",
            marks=pytest.mark.skipif(os.name != "posix", reason="uses fork and SIGTERM"),
        ),
    ],
)
async def test_interrupted_version_probe_reaps_child_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interruption: str
) -> None:
    script = touch(
        tmp_path / "probe.js",
        """\
import os
import signal
import sys
import time
from pathlib import Path

if os.environ["PROBE_MODE"] == "ignore-term-with-descendant":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if os.fork() == 0:
        # Hold both output pipes open until the test finishes checking the parent's exit.
        deadline = time.monotonic() + 15
        while not Path(__file__).with_suffix(".release").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        os._exit(0)
print("ready", flush=True)
time.sleep(15)
""",
    )
    cli = ResolvedCli(str(script), node=sys.executable)
    monkeypatch.setattr("minimax_code.client.resolve_cli", lambda *args: cli)
    client = MCode(MCodeOptions(env={**os.environ, "PROBE_MODE": interruption}))
    spawn_entered, release_spawn, reading = asyncio.Event(), asyncio.Event(), asyncio.Event()
    children: list[asyncio.subprocess.Process] = []
    create = asyncio.create_subprocess_exec
    communicate = asyncio.subprocess.Process.communicate

    async def spawn(*args: str, **kwargs: Any) -> asyncio.subprocess.Process:
        proc = await create(*args, **kwargs)
        children.append(proc)
        if len(children) == 1:
            assert proc.stdout is not None
            ready = await asyncio.wait_for(proc.stdout.readline(), 5)
            assert ready.rstrip(b"\r\n") == b"ready"
            spawn_entered.set()
            if interruption == "spawn":
                await release_spawn.wait()
        return proc

    async def start_read(
        proc: asyncio.subprocess.Process, input: bytes | None = None
    ) -> tuple[bytes, bytes]:
        reading.set()
        return await communicate(proc, input)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(asyncio.subprocess.Process, "communicate", start_read)
    monkeypatch.setattr(_cli, "_VERSION_SPAWN_HANDOFF_S", 0.05)
    monkeypatch.setattr(_cli, "_VERSION_TERMINATE_GRACE_S", 0.1)
    release_wait = asyncio.Event()
    if interruption == "timeout":
        monkeypatch.setattr(_cli, "_VERSION_TIMEOUT_S", 0.05)
        monkeypatch.setattr(_cli, "_VERSION_KILL_REAP_S", 0.1)
        wait = asyncio.subprocess.Process.wait

        async def delayed_wait(proc: asyncio.subprocess.Process) -> int:
            if proc is children[0]:
                await release_wait.wait()  # Simulate a delayed exit notification during cleanup.
            return await wait(proc)

        monkeypatch.setattr(asyncio.subprocess.Process, "wait", delayed_wait)
    probe = asyncio.create_task(client._prepare_cli())
    try:
        barrier = spawn_entered if interruption == "spawn" else reading
        await asyncio.wait_for(barrier.wait(), 5)
        if interruption != "timeout":
            probe.cancel()
            if interruption == "spawn":
                # Deliver cancellation while the spawn is still handing off the live child.
                await asyncio.sleep(0)
                probe.cancel()
        done, _ = await asyncio.wait({probe}, timeout=3)
        assert probe in done
        if interruption == "timeout":
            with pytest.raises(MCodeNotFoundError, match="--version") as caught:
                await probe
            assert isinstance(caught.value.__cause__, asyncio.TimeoutError)
        else:
            with pytest.raises(asyncio.CancelledError):
                await probe
        if interruption == "spawn":
            # Cancellation must reach the caller while the handoff is still blocked.
            assert children[0].returncode is None
            release_spawn.set()
            await asyncio.wait_for(children[0].wait(), 5)
        assert children[0].returncode is not None
        if sys.platform != "win32" and interruption == "ignore-term-with-descendant":
            assert children[0].returncode == -signal.SIGKILL
            assert children[0].stdout is not None and children[0].stdout.at_eof()
            assert children[0].stderr is not None and children[0].stderr.at_eof()
    finally:
        release_spawn.set()
        release_wait.set()
        script.with_suffix(".release").touch()
        if children and children[0].returncode is None:
            with contextlib.suppress(ProcessLookupError):
                children[0].kill()
            await asyncio.wait_for(children[0].wait(), 5)
        if not probe.done():
            probe.cancel()
        await asyncio.gather(probe, return_exceptions=True)

    touch(script, 'print("0.7.5")')
    monkeypatch.setattr(_cli, "_VERSION_TIMEOUT_S", 30)
    assert await client._prepare_cli() is cli
    assert await client._prepare_cli() is cli
    assert len(children) == 2


async def test_probe_cancellation_at_io_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = touch(tmp_path / "probe.js", 'print("0.7.5")')
    communicate = asyncio.subprocess.Process.communicate

    async def cancel_on_completion(proc: asyncio.subprocess.Process) -> tuple[bytes, bytes]:
        result = await communicate(proc)
        probe.cancel()
        return result

    monkeypatch.setattr(asyncio.subprocess.Process, "communicate", cancel_on_completion)
    cli = ResolvedCli(str(script), node=sys.executable)
    probe = asyncio.create_task(_cli.check_cli_version(cli, os.environ))
    with pytest.raises(asyncio.CancelledError):
        await probe
