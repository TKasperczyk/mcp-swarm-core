#!/usr/bin/env python3
"""Unit and integration tests for mcp-swarm-core.

Runnable via ``python3 tests/test_core.py`` or ``pytest tests/test_core.py``.
"""

import ast
import inspect
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mcp_swarm_core as core  # noqa: E402


class DummyBackend(core.SwarmBackend):
    """Minimal concrete backend exercising the full mcp-swarm-core stack."""

    server_name = "dummy-mcp-swarm"
    version = "0.1.0"
    product_name = "Dummy"
    tool_prefix = "dummy"
    uri_scheme = "dummy-swarm"
    branch_prefix = "dummy-swarm"
    session_param_name = "session_id"
    session_field_name = "session_id"
    session_label = "Session ID"
    prefer_observed_session_id = True
    process_check_cmd = "`pgrep -af 'dummy'`"
    server_instructions = "Dummy swarm server for testing."
    reply_extra_param_keys = ("cwd", "model")

    def __init__(self, script_path: Path, open_fn=None) -> None:
        self.script_path = script_path
        self._open_fn = open_fn
        self.cache = core.IncrementalJsonlCache(
            core.JsonlParserAdapter(
                new_state=self._new_state,
                clone_state=self._clone_state,
                consume_lines=self._consume_lines,
                finalize_views=self._finalize_views,
            )
        )
        self.tools = [
            {
                "name": "dummy",
                "description": "Run dummy",
                "inputSchema": {
                    "type": "object",
                    "properties": {"prompt": {"type": "string"}, "model": {"type": "string"}},
                    "required": ["prompt"],
                },
                "outputSchema": core.make_sync_output_schema("session_id"),
                "annotations": {
                    "readOnlyHint": False,
                    "destructiveHint": False,
                    "idempotentHint": False,
                    "openWorldHint": False,
                },
            },
            {
                "name": "dummy_async",
                "description": "Async dummy",
                "inputSchema": {
                    "type": "object",
                    "properties": {"prompt": {"type": "string"}},
                    "required": ["prompt"],
                },
                "outputSchema": core.make_async_output_schema(),
                "annotations": {
                    "readOnlyHint": False,
                    "destructiveHint": False,
                    "idempotentHint": False,
                    "openWorldHint": False,
                },
            },
            {
                "name": "dummy_reply",
                "description": "Reply dummy",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "session_id": {"type": "string"},
                        "prompt": {"type": "string"},
                    },
                    "required": ["session_id", "prompt"],
                },
                "outputSchema": core.make_reply_output_schema("session_id"),
                "annotations": {
                    "readOnlyHint": False,
                    "destructiveHint": False,
                    "idempotentHint": False,
                    "openWorldHint": False,
                },
            },
            {
                "name": "dummy_status",
                "description": "Status dummy",
                "inputSchema": {
                    "type": "object",
                    "properties": {"task_ids": {"type": "array", "items": {"type": "string"}}},
                    "required": ["task_ids"],
                },
                "outputSchema": core.make_status_output_schema("session_id"),
                "annotations": {
                    "readOnlyHint": True,
                    "destructiveHint": False,
                    "idempotentHint": True,
                    "openWorldHint": False,
                },
            },
            {
                "name": "dummy_wait",
                "description": "Wait dummy",
                "inputSchema": {
                    "type": "object",
                    "properties": {"task_ids": {"type": "array", "items": {"type": "string"}}},
                    "required": ["task_ids"],
                },
                "outputSchema": core.make_wait_output_schema("session_id"),
                "annotations": {
                    "readOnlyHint": True,
                    "destructiveHint": False,
                    "idempotentHint": True,
                    "openWorldHint": False,
                },
            },
            {
                "name": "dummy_cancel",
                "description": "Cancel dummy",
                "inputSchema": {
                    "type": "object",
                    "properties": {"task_id": {"type": "string"}},
                    "required": ["task_id"],
                },
                "outputSchema": core.make_cancel_output_schema(),
                "annotations": {
                    "readOnlyHint": False,
                    "destructiveHint": True,
                    "idempotentHint": True,
                    "openWorldHint": False,
                },
            },
        ]
        self.resources = [
            {
                "uri": "dummy-swarm:///server-info",
                "name": "Server Info",
                "description": "Info",
                "mimeType": "application/json",
            },
            {
                "uri": "dummy-swarm:///config",
                "name": "Config",
                "description": "Config",
                "mimeType": "application/json",
            },
            {
                "uri": "dummy-swarm:///tasks",
                "name": "Tasks",
                "description": "Tasks",
                "mimeType": "application/json",
            },
        ]

    @staticmethod
    def _new_state() -> Dict[str, Any]:
        return {
            "session_id": None,
            "model": None,
            "last_assistant_text": None,
            "errors": [],
            "warnings": [],
            "terminal_events": [],
            "terminal_error": None,
            "saw_json": False,
            "saw_turn_started": False,
            "phase": "starting",
            "tools_called": 0,
            "last_tool": None,
            "last_tool_args": None,
            "last_reasoning": None,
            "last_assistant_preview": None,
        }

    @staticmethod
    def _clone_state(state: Dict[str, Any]) -> Dict[str, Any]:
        c = dict(state)
        c["errors"] = list(state["errors"])
        c["warnings"] = list(state["warnings"])
        c["terminal_events"] = list(state["terminal_events"])
        return c

    @staticmethod
    def _consume_lines(state: Dict[str, Any], lines: List[str]) -> None:
        for raw in lines:
            line = raw.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            state["saw_json"] = True
            etype = ev.get("event", "")
            if etype == "init":
                state["session_id"] = ev.get("session_id")
                state["model"] = ev.get("model")
                state["phase"] = "running"
                state["saw_turn_started"] = True
            elif etype == "tool":
                state["tools_called"] += 1
                state["last_tool"] = str(ev.get("name", "tool"))
                state["last_tool_args"] = str(ev.get("args", ""))[:150]
            elif etype == "done":
                state["terminal_events"].append("completed")
                txt = ev.get("text", "")
                if isinstance(txt, str) and txt:
                    state["last_assistant_text"] = txt
                    state["last_assistant_preview"] = txt[-300:]
            elif etype == "fail":
                state["terminal_events"].append("failed")
                state["terminal_error"] = core.error_message(ev.get("error"))

    @staticmethod
    def _finalize_views(state: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        t_events = list(state["terminal_events"])
        t_types = set(t_events)
        t_status = next(iter(t_types)) if len(t_types) == 1 else None
        t_conflict = len(t_types) > 1
        analysis = {
            "session_id": state["session_id"],
            "model": state["model"],
            "last_assistant_text": state["last_assistant_text"],
            "errors": list(state["errors"]),
            "warnings": list(state["warnings"]),
            "terminal_events": t_events,
            "terminal_status": t_status,
            "terminal_error": state["terminal_error"],
            "terminal_conflict": t_conflict,
            "saw_json": state["saw_json"],
            "saw_turn_started": state["saw_turn_started"],
        }
        status = {
            "phase": t_status or ("unknown (conflicting terminal events)" if t_conflict else state["phase"]),
            "tools_called": state["tools_called"],
            "last_tool": state["last_tool"],
            "last_tool_args": state["last_tool_args"],
            "last_reasoning": state["last_reasoning"],
            "last_assistant_text": state["last_assistant_preview"],
            "last_error": state["errors"][-1] if state["errors"] else None,
            "last_warning": state["warnings"][-1] if state["warnings"] else None,
            "terminal_error": state["terminal_error"],
            "terminal_conflict": t_conflict,
        }
        return analysis, status

    def build_command(self, params: Dict[str, Any]) -> Tuple[List[str], Optional[str]]:
        cmd = ["dummy"]
        if params.get("model"):
            cmd.extend(["--model", str(params["model"])])
        if params.get("session_id"):
            cmd.extend(["--session", str(params["session_id"])])
        cwd = params.get("cwd")
        return cmd, os.path.abspath(cwd) if cwd else None

    def exec_argv(self, cmd: List[str]) -> List[str]:
        return [sys.executable, str(self.script_path)] + cmd[1:]

    def resolve_model(self, params: Optional[Dict[str, Any]] = None) -> Optional[str]:
        m = (params or {}).get("model")
        return m.strip() if isinstance(m, str) and m.strip() else None

    def parse_jsonl_file(self, stdout_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        return self.cache.parse_file(stdout_path, open_fn=self._open_fn)

    def parse_jsonl_text(self, jsonl_text: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        return self.cache.parse_text(jsonl_text)

    def invalidate_jsonl_cache(self, stdout_path: Path) -> None:
        self.cache.invalidate(stdout_path)

    def extract_result(
        self, stdout: str, stderr: str, analysis: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, Optional[str]]:
        if analysis is None:
            analysis, _ = self.parse_jsonl_text(stdout)
        if analysis.get("saw_json") and analysis.get("last_assistant_text"):
            return analysis["last_assistant_text"], analysis.get("session_id")
        return (stdout.strip() or stderr.strip() or "No output"), analysis.get("session_id")

    def get_config_resource(self) -> Dict[str, Any]:
        return {"mode": "test"}


def _make_server(tmp_dir: Path, script_body: str):
    script = tmp_dir / "fake_cli.py"
    script.write_text(script_body, encoding="utf-8")
    frames: List[Dict[str, Any]] = []
    lock = threading.Lock()

    def capture(frame: Dict[str, Any]) -> None:
        with lock:
            frames.append(frame)

    hooks = core.RuntimeHooks(
        task_dir=tmp_dir / "tasks",
        worktree_base_dir=tmp_dir / "worktrees",
        branch_prefix="dummy-swarm",
        wait_min_timeout=1,
        progress_interval=1,
        poll_interval=0.1,
        send_fn=capture,
    )
    backend = DummyBackend(script)
    server = core.McpSwarmServer(backend, hooks)
    return server, frames


def test_sigchld_handler_lock_free_and_no_import_side_effect():
    src = inspect.getsource(core.sigchld_handler)
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "logging":
            raise AssertionError("sigchld_handler must not reference logging")

    # Importing mcp_swarm_core on a worker thread must NOT fail with ValueError
    # (no import-time signal.signal side effect).
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, threading; "
                f"sys.path.insert(0, {str(Path(__file__).resolve().parent.parent)!r}); "
                "err = []; "
                "t = threading.Thread(target=lambda: (__import__('mcp_swarm_core'))); "
                "t.start(); t.join(); "
                "import mcp_swarm_core as c; assert c.install_sigchld_handler() in (True, False)"
            ),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"worker-thread import failed: {proc.stderr}"


def test_task_id_validation_private_dir_and_win_guard():
    assert core.validate_task_id("deadbeef") is True
    assert core.validate_task_id("a" * 32) is True
    # Trailing newline must be rejected (fullmatch, not match+$)
    assert core.validate_task_id("deadbeef\n") is False
    assert core.validate_task_id("../deadbeef") is False

    # Token count 550 must NOT misclassify as HTTP 5xx
    c = core.classify_failure("Total tokens: 550; unknown error")
    assert c["category"] == "unknown", f"false 5xx match: {c}"
    c503 = core.classify_failure("HTTP 503 Service Unavailable")
    assert c503["category"] == "provider_5xx"

    if not core.IS_WINDOWS:
        # win_* helpers raise RuntimeError (not NameError) on POSIX
        try:
            core.win_kill_tree(12345)
            raise AssertionError("expected RuntimeError on POSIX")
        except RuntimeError:
            pass

        # ensure_private_dir refuses symlinks
        with tempfile.TemporaryDirectory() as td:
            real_dir = Path(td) / "real"
            real_dir.mkdir()
            link = Path(td) / "sym"
            link.symlink_to(real_dir)
            try:
                core.ensure_private_dir(link)
                raise AssertionError("expected PermissionError for symlink dir")
            except PermissionError:
                pass
            priv = core.ensure_private_dir(Path(td) / "private")
            assert priv.is_dir() and (os.lstat(str(priv)).st_mode & 0o077) == 0


def test_request_id_validation_and_cancellation_tracker():
    assert core.is_valid_request_id("abc") is True
    assert core.is_valid_request_id(42) is True
    assert core.is_valid_request_id(1.5) is True
    assert core.is_valid_request_id(True) is False
    assert core.is_valid_request_id(False) is False
    assert core.is_valid_request_id([1]) is False
    assert core.is_valid_request_id({"a": 1}) is False
    assert core.is_valid_request_id(float("nan")) is False
    assert core.is_valid_request_id(float("inf")) is False

    tracker = core.CancellationTracker(max_entries=3)
    for i in range(5):
        tracker.mark_cancelled(i)
    assert len(tracker.cancelled_requests) <= 3
    assert tracker.is_cancelled(4) is True
    assert tracker.consume_if_cancelled(4) is True
    assert tracker.is_cancelled(4) is False


def test_incremental_jsonl_cache_unicode_and_growth():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "out.stdout"
        backend = DummyBackend(Path(td) / "unused.py")
        msg = "line1\u2028line2\u2029line3\x85end"
        lines = [json.dumps({"event": "init", "session_id": "s-1", "model": "m-1"}, ensure_ascii=False)]
        for i in range(150):
            lines.append(
                json.dumps({"event": "tool", "name": "sh", "args": f"cmd-{i} " + ("x" * 60)}, ensure_ascii=False)
            )
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        assert p.stat().st_size > backend.cache.min_bytes

        a1, s1 = backend.parse_jsonl_file(p)
        assert a1["session_id"] == "s-1"
        assert s1["tools_called"] == 150

        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "done", "text": msg}, ensure_ascii=False) + "\n")
        a2, s2 = backend.parse_jsonl_file(p)
        assert a2["terminal_status"] == "completed"
        assert a2["last_assistant_text"] == msg
        assert s2["phase"] == "completed"


def test_protocol_discover_initialize_tasks_cancel_and_timeout():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        server, frames = _make_server(
            tmp,
            """
import json, sys
prompt = sys.stdin.read()
print(json.dumps({"event": "init", "session_id": "sess-99", "model": "dummy-v1"}), flush=True)
print(json.dumps({"event": "tool", "name": "read", "args": "foo.py"}), flush=True)
print(json.dumps({"event": "done", "text": "REPLY:" + prompt}), flush=True)
""",
        )

        # initialize negotiation
        server.handle({"jsonrpc": "2.0", "id": 100, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
        assert frames.pop()["result"]["protocolVersion"] == "2024-11-05"
        server.handle({"jsonrpc": "2.0", "id": 101, "method": "initialize", "params": {"protocolVersion": "2099-01-01"}})
        assert frames.pop()["result"]["protocolVersion"] == core.DEFAULT_PROTOCOL_VERSION

        # server/discover
        server.handle({"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {}})
        disc = frames.pop()["result"]
        assert disc["resultType"] == "complete"
        assert disc["serverInfo"]["name"] == "dummy-mcp-swarm"
        assert core.TASKS_EXTENSION_ID in disc["capabilities"]["extensions"]

        # unsupported version -> -32022
        server.handle({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "ping",
            "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "2099-01-01"}},
        })
        assert frames.pop()["error"]["code"] == -32022

        # unknown notification -> zero frames
        server.handle({"jsonrpc": "2.0", "method": "notifications/random"})
        assert frames == []

        # sync tool call
        server.handle({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "dummy", "arguments": {"prompt": "hello core"}},
        })
        res = frames.pop()["result"]
        assert res["isError"] is False
        assert "REPLY:hello core" in res["content"][0]["text"]
        assert res["structuredContent"]["session_id"] == "sess-99"
        assert res["structuredContent"]["model"] == "dummy-v1"

        # Pre-cancelled async request must NOT launch any task
        server.cancellations.mark_cancelled(999)
        before_metas = set((tmp / "tasks").glob("*.meta"))
        server.handle({
            "jsonrpc": "2.0",
            "id": 999,
            "method": "tools/call",
            "params": {"name": "dummy_async", "arguments": {"prompt": "cancelled"}},
        })
        assert set((tmp / "tasks").glob("*.meta")) == before_metas
        assert frames == []

        # MCP Tasks extension lifecycle
        tasks_meta = {
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                "io.modelcontextprotocol/clientCapabilities": {
                    "extensions": {core.TASKS_EXTENSION_ID: {}},
                },
            }
        }
        server.handle({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "dummy", "arguments": {"prompt": "task hello"}, **tasks_meta},
        })
        create_res = frames.pop()["result"]
        assert create_res["resultType"] == "task"
        tid = create_res["taskId"]
        assert len(tid) == 32

        final = None
        for _ in range(60):
            server.handle({"jsonrpc": "2.0", "id": 5, "method": "tasks/get", "params": {"taskId": tid, **tasks_meta}})
            poll = frames.pop()["result"]
            if poll["status"] != "working":
                final = poll
                break
            time.sleep(0.05)
        assert final is not None and final["status"] == "completed"
        assert final["result"]["isError"] is False
        assert "REPLY:task hello" in final["result"]["content"][0]["text"]

        # tasks/cancel on already-completed -> -32602
        server.handle({"jsonrpc": "2.0", "id": 50, "method": "tasks/cancel", "params": {"taskId": tid, **tasks_meta}})
        assert frames.pop()["error"]["code"] == -32602

        # Resources
        for uri in ("dummy-swarm:///server-info", "dummy-swarm:///config", "dummy-swarm:///tasks"):
            server.handle({"jsonrpc": "2.0", "id": 6, "method": "resources/read", "params": {"uri": uri}})
            r = frames.pop()["result"]
            parsed = json.loads(r["contents"][0]["text"])
            assert parsed is not None


def test_worktree_lifecycle_guard_and_async_cancel_tree():
    if sys.platform == "win32":
        return
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        repo = tmp / "repo"
        repo.mkdir()
        git_env = dict(os.environ)
        git_env["GIT_AUTHOR_NAME"] = "Test"
        git_env["GIT_AUTHOR_EMAIL"] = "t@example.com"
        git_env["GIT_COMMITTER_NAME"] = "Test"
        git_env["GIT_COMMITTER_EMAIL"] = "t@example.com"
        subprocess.run(["git", "init", "-q", str(repo)], check=True, env=git_env)
        (repo / "f.txt").write_text("v1\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", "f.txt"], check=True, env=git_env)
        subprocess.run(
            ["git", "-C", str(repo), "-c", "commit.gpgsign=false", "commit", "-q", "-m", "init"],
            check=True,
            env=git_env,
        )

        wts_dir = tmp / "wts"
        wt_root, wt_cwd, branch = core.create_worktree(
            "ab12cd34",
            str(repo),
            worktree_base_dir=wts_dir,
            branch_prefix="core-test",
        )
        assert Path(wt_root).exists()
        assert branch == "core-test/ab12cd34"

        # Guard: remove_worktree must refuse removing a path outside worktree_base_dir
        assert core.remove_worktree(str(repo), "main", worktree_base_dir=wts_dir) is False
        assert repo.exists()

        assert core.remove_worktree(wt_root, branch, worktree_base_dir=wts_dir) is True
        assert not Path(wt_root).exists()

        # Process tree cancellation + wait timeout + private transcript permissions
        gc_file = tmp / "gc.pid"
        server, frames = _make_server(
            tmp,
            f"""
import subprocess, sys, time
from pathlib import Path
gc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
Path({str(gc_file)!r}).write_text(str(gc.pid))
time.sleep(60)
""",
        )
        server.handle({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "dummy_async", "arguments": {"prompt": "wait"}},
        })
        tid = frames.pop()["result"]["structuredContent"]["task_id"]

        # Verify task transcript files were created 0o600 (owner-only)
        assert (os.lstat(str(tmp / "tasks" / f"{tid}.stdout")).st_mode & 0o077) == 0
        assert (os.lstat(str(tmp / "tasks" / f"{tid}.stderr")).st_mode & 0o077) == 0

        for _ in range(50):
            if gc_file.exists():
                break
            time.sleep(0.05)
        assert gc_file.exists()
        gc_pid = int(gc_file.read_text().strip())
        assert core.is_alive(gc_pid)

        # Wait timeout does NOT kill the task
        server.handle({
            "jsonrpc": "2.0",
            "id": 105,
            "method": "tools/call",
            "params": {"name": "dummy_wait", "arguments": {"task_ids": [tid], "timeout": 1}},
        })
        w_res = frames.pop()["result"]
        assert w_res["structuredContent"]["tasks"][0]["status"] == "timeout"
        assert core.is_alive(gc_pid)

        # Cancel kills leader AND grandchild
        server.handle({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "dummy_cancel", "arguments": {"task_id": tid}},
        })
        assert frames.pop()["result"]["structuredContent"]["status"] == "cancelled"
        for _ in range(40):
            if not core.is_alive(gc_pid):
                break
            time.sleep(0.05)
        assert not core.is_alive(gc_pid)


def test_safe_which_windows_skips_cwd_and_relative_entries():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        cwd_dir = base / "repo"
        real_bin = base / "real_bin"
        rel_bin = cwd_dir / "rel_bin"
        cwd_dir.mkdir()
        real_bin.mkdir()
        rel_bin.mkdir()

        # Plant decoy binaries in cwd and a relative dir, plus clean binary in real_bin
        for d in (cwd_dir, rel_bin, real_bin):
            (d / "git.exe").write_text("bin", encoding="utf-8")
        (cwd_dir / "only_in_cwd.exe").write_text("decoy", encoding="utf-8")

        old_cwd = os.getcwd()
        old_path = os.environ.get("PATH")
        old_pathext = os.environ.get("PATHEXT")
        try:
            os.chdir(str(cwd_dir))
            os.environ["PATHEXT"] = ".COM;.EXE;.BAT;.CMD"
            os.environ["PATH"] = f".;{cwd_dir};rel_bin;{real_bin}"

            found_git = core.safe_which("git", is_windows=True)
            assert found_git == os.path.abspath(str(real_bin / "git.exe")), f"got {found_git}"
            assert core.safe_which("git.exe", is_windows=True) == os.path.abspath(
                str(real_bin / "git.exe")
            )
            # Binary existing ONLY in cwd must never be resolved
            assert core.safe_which("only_in_cwd", is_windows=True) is None
        finally:
            os.chdir(old_cwd)
            if old_path is None:
                os.environ.pop("PATH", None)
            else:
                os.environ["PATH"] = old_path
            if old_pathext is None:
                os.environ.pop("PATHEXT", None)
            else:
                os.environ["PATHEXT"] = old_pathext


def test_prepare_log_and_runtime_dir_overrides_and_default_worktree_dir():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        # 1. Explicit user log override in /tmp (owned by root) must NOT raise or chmod /tmp
        if not core.IS_WINDOWS and Path("/tmp").exists():
            tmp_mode_before = os.lstat("/tmp").st_mode
            core.prepare_log_parent("/tmp/mcp_swarm_core_test.log", is_default=False)
            assert os.lstat("/tmp").st_mode == tmp_mode_before

        # 2. Explicit user log override in a 0755 user dir must NOT chmod it to 0700
        user_dir = base / "proj"
        user_dir.mkdir(mode=0o755)
        os.chmod(str(user_dir), 0o755)
        core.prepare_log_parent(user_dir / "app.log", is_default=False)
        if not core.IS_WINDOWS:
            assert (os.lstat(str(user_dir)).st_mode & 0o777) == 0o755

        # 3. Explicit task dir override pointing at a symlink must work
        real_target = base / "real_tasks"
        real_target.mkdir()
        link_tasks = base / "link_tasks"
        if not core.IS_WINDOWS:
            os.symlink(str(real_target), str(link_tasks))
            core.prepare_runtime_dir(link_tasks, is_default=False)

        # 4. Default paths DO enforce private 0700 ownership on both base and child
        default_base = base / "app-default"
        default_tasks = default_base / "tasks"
        core.prepare_runtime_dir(default_tasks, is_default=True, default_base=default_base)
        if not core.IS_WINDOWS:
            assert (os.lstat(str(default_base)).st_mode & 0o077) == 0
            assert (os.lstat(str(default_tasks)).st_mode & 0o077) == 0

        # 5. default_worktree_dir uses XDG_CACHE_HOME, NOT XDG_RUNTIME_DIR
        cache_dir = base / "cache"
        cache_dir.mkdir()
        rt_dir = base / "runtime"
        rt_dir.mkdir()
        old_cache = os.environ.get("XDG_CACHE_HOME")
        old_rt = os.environ.get("XDG_RUNTIME_DIR")
        try:
            os.environ["XDG_CACHE_HOME"] = str(cache_dir)
            os.environ["XDG_RUNTIME_DIR"] = str(rt_dir)
            wt_default = core.default_worktree_dir("demo-swarm")
            if not core.IS_WINDOWS:
                assert wt_default == str(cache_dir / "demo-swarm" / "worktrees")
                assert str(rt_dir) not in wt_default
        finally:
            if old_cache is None:
                os.environ.pop("XDG_CACHE_HOME", None)
            else:
                os.environ["XDG_CACHE_HOME"] = old_cache
            if old_rt is None:
                os.environ.pop("XDG_RUNTIME_DIR", None)
            else:
                os.environ["XDG_RUNTIME_DIR"] = old_rt


def test_cleanup_defers_worktree_with_active_or_recent_reply():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        task_dir = tmp / "tasks"
        wt_dir = tmp / "wts"
        task_dir.mkdir()
        wt_dir.mkdir()

        wt_path = wt_dir / "11112222"
        wt_path.mkdir()
        removed = []

        backend = DummyBackend(sys.executable)
        hooks = core.RuntimeHooks(
            task_dir=lambda: task_dir,
            worktree_base_dir=lambda: wt_dir,
            task_max_age=lambda: 60,
            wait_min_timeout=lambda: 1,
            poll_interval=lambda: 0.1,
            progress_interval=lambda: 60,
            log_file=lambda: str(tmp / "log"),
            log_level=lambda: "WARNING",
            remove_worktree_fn=lambda p, b: (removed.append((p, b)) or True),
        )
        tm = core.TaskManager(backend, hooks)

        old_ts = time.time() - 3600
        # Expired creator task owning wt_path
        (task_dir / "11112222.meta").write_text(
            json.dumps({
                "task_id": "11112222",
                "status": "completed",
                "started_at": old_ts,
                "completed_at": old_ts,
                "last_updated_at": old_ts,
                "worktree_root": str(wt_path),
                "worktree_path": str(wt_path),
                "worktree_branch": "dummy-swarm/11112222",
            }),
            encoding="utf-8",
        )
        # Recent reply task referencing a cwd inside wt_path
        (task_dir / "33334444.meta").write_text(
            json.dumps({
                "task_id": "33334444",
                "status": "completed",
                "started_at": time.time() - 10,
                "completed_at": time.time() - 5,
                "last_updated_at": time.time() - 5,
                "cwd": str(wt_path),
            }),
            encoding="utf-8",
        )
        tm.cleanup_old_tasks()
        assert removed == [], f"worktree was removed while recent reply referenced it: {removed}"
        assert (task_dir / "11112222.meta").exists()

        # Touching activity via _touch_worktree_activity also bumps last_updated_at
        tm._touch_worktree_activity(str(wt_path))
        refreshed = json.loads((task_dir / "11112222.meta").read_text(encoding="utf-8"))
        assert refreshed["last_updated_at"] > old_ts


def test_models_tool_resource_and_probe_helpers():
    # 1. Opt-in guard: DummyBackend without dummy_models returns -32601 / -32602
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        sent = []
        hooks = core.RuntimeHooks(
            task_dir=lambda: tmp / "tasks",
            worktree_base_dir=lambda: tmp / "wts",
            send_fn=lambda msg: sent.append(msg),
        )
        base_server = core.McpSwarmServer(DummyBackend(sys.executable), hooks)
        base_server.handle({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "dummy_models", "arguments": {}},
        })
        assert sent[-1]["error"]["code"] == -32601
        base_server.handle({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "resources/read",
            "params": {"uri": "dummy-swarm:///models"},
        })
        assert sent[-1]["error"]["code"] == -32602

    # 2. Backend opting into dummy_models + dummy-swarm:///models
    class ModelsBackend(DummyBackend):
        def __init__(self) -> None:
            super().__init__(sys.executable)
            self.fail_next = False
            self.tools = list(self.tools) + [{
                "name": "dummy_models",
                "description": "List models",
                "inputSchema": {"type": "object", "properties": {"include_hidden": {"type": "boolean"}}},
                "outputSchema": core.make_models_output_schema(),
            }]
            self.resources = list(self.resources) + [{
                "uri": "dummy-swarm:///models",
                "name": "Available Models",
                "description": "Available models",
                "mimeType": "application/json",
            }]

        def validate_models_params(self, args):
            if "include_hidden" in args and not isinstance(args["include_hidden"], bool):
                return "include_hidden must be a boolean"
            return None

        def list_models(self, params=None):
            if self.fail_next:
                raise RuntimeError("cli unavailable")
            include_hidden = bool((params or {}).get("include_hidden"))
            models = [
                {
                    "id": "demo-pro",
                    "display_name": "Demo Pro",
                    "default_effort": "medium",
                    "supported_efforts": ["low", "medium", "high"],
                    "is_default": True,
                }
            ]
            if include_hidden:
                models.append({"id": "demo-internal", "hidden": True})
            return {
                "models": models,
                "default_model": "demo-pro",
                "source": "cli",
            }

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        sent = []
        backend = ModelsBackend()
        hooks = core.RuntimeHooks(
            task_dir=lambda: tmp / "tasks",
            worktree_base_dir=lambda: tmp / "wts",
            send_fn=lambda msg: sent.append(msg),
        )
        server = core.McpSwarmServer(backend, hooks)

        # Validation error -> -32602
        server.handle({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "dummy_models", "arguments": {"include_hidden": "yes"}},
        })
        assert sent[-1]["error"]["code"] == -32602

        # Tool call success
        server.handle({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "dummy_models", "arguments": {"include_hidden": True}},
        })
        res = sent[-1]["result"]
        assert res["isError"] is False
        assert len(res["structuredContent"]["models"]) == 2
        assert "demo-pro" in res["content"][0]["text"]
        assert "demo-internal" in res["content"][0]["text"]
        assert "[hidden]" in res["content"][0]["text"]

        # Resource read success
        server.handle({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "resources/read",
            "params": {"uri": "dummy-swarm:///models"},
        })
        payload = json.loads(sent[-1]["result"]["contents"][0]["text"])
        assert len(payload["models"]) == 1
        assert payload["default_model"] == "demo-pro"

        # Runtime failure -> isError True on tool call, JSON-RPC -32603 on resource read
        backend.fail_next = True
        server.handle({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {"name": "dummy_models", "arguments": {}},
        })
        err_res = sent[-1]["result"]
        assert err_res["isError"] is True
        assert err_res["structuredContent"]["models"] == []
        assert "cli unavailable" in err_res["structuredContent"]["error"]

        server.handle({
            "jsonrpc": "2.0",
            "id": 14,
            "method": "resources/read",
            "params": {"uri": "dummy-swarm:///models"},
        })
        assert "error" in sent[-1]
        assert sent[-1]["error"]["code"] == -32603
        assert "cli unavailable" in sent[-1]["error"]["message"]

    # 3. run_cli_capture success and timeout
    rc, out, err = core.run_cli_capture(
        [sys.executable, "-c", "import sys; print('ok'); sys.stderr.write('note\\n')"],
        timeout=5.0,
    )
    assert rc == 0 and out.strip() == "ok" and err.strip() == "note"

    try:
        core.run_cli_capture([sys.executable, "-c", "import time; time.sleep(10)"], timeout=0.3)
        raise AssertionError("expected TimeoutError")
    except TimeoutError:
        pass

    # 4. run_jsonl_exchange interactive roundtrip and timeout
    def _exchange(stdin, stdout):
        stdin.write(json.dumps({"ping": 1}) + "\n")
        stdin.flush()
        line = stdout.readline()
        return json.loads(line)

    reply, stderr_txt = core.run_jsonl_exchange(
        [
            sys.executable,
            "-u",
            "-c",
            "import json, sys; d=json.loads(sys.stdin.readline()); sys.stderr.write('diag\\n'); print(json.dumps({'pong': d['ping']}), flush=True)",
        ],
        _exchange,
        timeout=5.0,
    )
    assert reply == {"pong": 1}
    assert "diag" in stderr_txt

    try:
        core.run_jsonl_exchange(
            [sys.executable, "-u", "-c", "import time; time.sleep(10)"],
            lambda _i, o: o.readline(),
            timeout=0.3,
        )
        raise AssertionError("expected TimeoutError")
    except TimeoutError:
        pass

    # 5. Descendant holding stderr open after leader exits must not hang cleanup
    if not core.IS_WINDOWS:
        with tempfile.TemporaryDirectory() as td:
            pid_file = Path(td) / "grandchild.pid"
            leader_code = (
                "import json, subprocess, sys; "
                "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)']); "
                f"open({str(pid_file)!r}, 'w').write(str(gc.pid)); "
                "d = json.loads(sys.stdin.readline()); "
                "print(json.dumps({'pong': d['ping']}), flush=True)"
            )
            t0 = time.monotonic()
            gc_reply, _ = core.run_jsonl_exchange(
                [sys.executable, "-u", "-c", leader_code],
                _exchange,
                timeout=0.8,
            )
            elapsed = time.monotonic() - t0
            assert gc_reply == {"pong": 1}
            assert elapsed < 1.8, f"cleanup hung waiting on descendant stderr: {elapsed:.2f}s"
            gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
            time.sleep(0.1)
            assert not core.is_alive(gc_pid), f"grandchild pid {gc_pid} survived cleanup"

    # 6. Non-blocking ///models resource read + cancellation kills running probe child
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        pid_file = tmp / "probe.pid"

        class SlowProbeBackend(ModelsBackend):
            def __init__(self, hooks_ref: core.RuntimeHooks) -> None:
                super().__init__()
                self._hooks_ref = hooks_ref

            def list_models(self, params=None):
                sleep_s = float((params or {}).get("sleep", 0.35))
                code = (
                    "import os, sys, time; "
                    f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
                    f"time.sleep({sleep_s}); "
                    "print('ok')"
                )
                self._hooks_ref.run_cli_capture([sys.executable, "-c", code], timeout=10.0)
                return {"models": [{"id": "slow-1"}], "source": "cli"}

        sent_lock = threading.Lock()
        sent_frames = []
        frame_event = threading.Event()

        def _capture_send(msg):
            with sent_lock:
                sent_frames.append(msg)
            frame_event.set()

        hooks = core.RuntimeHooks(
            task_dir=lambda: tmp / "tasks",
            worktree_base_dir=lambda: tmp / "wts",
            send_fn=_capture_send,
        )
        slow_backend = SlowProbeBackend(hooks)
        slow_server = core.McpSwarmServer(slow_backend, hooks)

        # Verify dispatcher marks ///models resource read as threaded
        assert slow_server._should_dispatch_threaded(
            {"method": "resources/read", "params": {"uri": "dummy-swarm:///models"}}
        ) is True
        assert slow_server._should_dispatch_threaded(
            {"method": "resources/read", "params": {"uri": "dummy-swarm:///config"}}
        ) is False

        # Cancel a sleeping tools/call probe via notifications/cancelled
        worker = threading.Thread(
            target=slow_server.handle_threaded,
            args=({
                "jsonrpc": "2.0",
                "id": 901,
                "method": "tools/call",
                "params": {"name": "dummy_models", "arguments": {"sleep": 10.0}},
            },),
            daemon=True,
        )
        worker.start()
        deadline = time.monotonic() + 3.0
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert pid_file.exists(), "probe child never wrote its PID"
        probe_pid = int(pid_file.read_text(encoding="utf-8").strip())

        slow_server.handle({
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {"requestId": 901},
        })
        worker.join(timeout=3.0)
        assert not worker.is_alive(), "cancelled probe worker did not exit"
        assert not core.is_alive(probe_pid), f"cancelled probe pid {probe_pid} survived"
        assert not any(f.get("id") == 901 for f in sent_frames), "cancelled probe sent a response"

        # Verify terminate_all on shutdown kills an active probe too
        pid_file.unlink(missing_ok=True)
        worker2 = threading.Thread(
            target=slow_server.handle_threaded,
            args=({
                "jsonrpc": "2.0",
                "id": 902,
                "method": "resources/read",
                "params": {"uri": "dummy-swarm:///models"},
            },),
            daemon=True,
        )
        # Override list_models sleep via a long default for shutdown check
        orig_list = slow_backend.list_models
        slow_backend.list_models = lambda params=None: orig_list({"sleep": 10.0})
        worker2.start()
        deadline = time.monotonic() + 3.0
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert pid_file.exists(), "resource probe child never wrote its PID"
        probe_pid2 = int(pid_file.read_text(encoding="utf-8").strip())
        slow_server.sync_procs.terminate_all(
            is_windows=hooks.is_windows(), win_kill_tree_fn=hooks.win_kill_tree
        )
        worker2.join(timeout=3.0)
        assert not worker2.is_alive(), "shutdown probe worker did not exit"
        assert not core.is_alive(probe_pid2), f"shutdown probe pid {probe_pid2} survived"


def test_codex_thread_id_propagation_from_meta():
    thread_a = "01a254fd-a32f-7c00-92e0-1d36f78a8328"
    thread_b = "01a254fd-a32f-7c00-92e0-1d36f78a8329"
    root_session = "01a254fd-a32f-7c00-92e0-1d36f78a8300"

    # 1. Pure extraction edge cases
    assert (
        core.extract_codex_thread_id({
            "threadId": thread_a,
            "sessionId": root_session,
            "x-codex-turn-metadata": {
                "thread_id": thread_a,
                "session_id": root_session,
            },
        })
        == thread_a
    )
    assert (
        core.caller_env_from_meta({
            "threadId": thread_a,
            "x-codex-turn-metadata": {"thread_id": thread_a},
        })
        == {"CODEX_THREAD_ID": thread_a}
    )
    # Conflict between threadId and x-codex-turn-metadata.thread_id is rejected
    # and explicitly scrubs any ambient CODEX_THREAD_ID.
    conflict_meta = {
        "threadId": thread_a,
        "x-codex-turn-metadata": {"thread_id": thread_b},
    }
    assert core.extract_codex_thread_id(conflict_meta) is None
    assert core.caller_env_from_meta(conflict_meta) == {"CODEX_THREAD_ID": None}
    # Malformed threadId or non-dict turn metadata is rejected and scrubs ambient ID
    bad_uuid_meta = {
        "threadId": "not-a-uuid",
        "x-codex-turn-metadata": {"thread_id": thread_a},
    }
    assert core.extract_codex_thread_id(bad_uuid_meta) is None
    assert core.caller_env_from_meta(bad_uuid_meta) == {"CODEX_THREAD_ID": None}
    bad_turn_meta = {
        "threadId": thread_a,
        "x-codex-turn-metadata": "bad",
    }
    assert core.extract_codex_thread_id(bad_turn_meta) is None
    assert core.caller_env_from_meta(bad_turn_meta) == {"CODEX_THREAD_ID": None}
    # Codex client with neither threadId nor turn metadata leaves env inheritance alone
    assert core.caller_env_from_meta({}, client_name="codex-mcp-client") is None
    # Turn metadata thread_id alone is accepted when threadId is omitted
    assert (
        core.extract_codex_thread_id({
            "x-codex-turn-metadata": {"thread_id": thread_a},
        })
        == thread_a
    )
    # Non-Codex clients sending _meta.threadId without x-codex-turn-metadata are ignored
    assert core.extract_codex_thread_id({"threadId": thread_a}) is None
    assert (
        core.extract_codex_thread_id({"threadId": thread_a}, client_name="claude-code")
        is None
    )
    # Codex clientInfo allows threadId without x-codex-turn-metadata
    assert (
        core.extract_codex_thread_id(
            {"threadId": thread_b}, client_name="codex-mcp-client"
        )
        == thread_b
    )
    assert (
        core.extract_codex_thread_id({
            "threadId": thread_b,
            "io.modelcontextprotocol/clientInfo": {"name": "codex-mcp-client"},
        })
        == thread_b
    )

    # 2. End-to-end subprocess propagation across sync, async, reply, MCP Tasks,
    #    and 1-arg hooks.start_async_fn shims (like codex-mcp-swarm).
    echo_env_script = (
        "import json, os, sys\n"
        "val = os.environ.get('CODEX_THREAD_ID', '<unset>')\n"
        "custom = os.environ.get('CUSTOM_FLAG', '<unset>')\n"
        "print(json.dumps({'event': 'init', 'session_id': 'sess-env', 'model': 'm1'}), flush=True)\n"
        "print(json.dumps({'event': 'done', 'text': f'codex={val} custom={custom}'}), flush=True)\n"
    )
    saved_env = os.environ.pop("CODEX_THREAD_ID", None)
    try:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            server, frames = _make_server(tmp, echo_env_script)
            codex_meta_a = {
                "threadId": thread_a,
                "sessionId": root_session,
                "x-codex-turn-metadata": {
                    "thread_id": thread_a,
                    "session_id": root_session,
                },
            }
            codex_meta_b = {
                "threadId": thread_b,
                "x-codex-turn-metadata": {"thread_id": thread_b},
            }

            # Sync tool call
            server.handle({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "dummy",
                    "arguments": {"prompt": "hi"},
                    "_meta": codex_meta_a,
                },
            })
            assert f"codex={thread_a}" in frames[-1]["result"]["content"][0]["text"]

            # Async tool call (direct)
            server.handle({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "dummy_async",
                    "arguments": {"prompt": "hi"},
                    "_meta": codex_meta_a,
                },
            })
            tid_direct = frames[-1]["result"]["structuredContent"]["task_id"]
            server.handle({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "dummy_wait", "arguments": {"task_ids": [tid_direct]}},
            })
            assert f"codex={thread_a}" in frames[-1]["result"]["content"][0]["text"]

            # Reply tool call (sync)
            server.handle({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "dummy_reply",
                    "arguments": {"session_id": "sess-env", "prompt": "again"},
                    "_meta": codex_meta_b,
                },
            })
            assert f"codex={thread_b}" in frames[-1]["result"]["content"][0]["text"]

            # MCP Tasks (sync + reply)
            for req_id, tool_name, args in (
                (5, "dummy", {"prompt": "task sync"}),
                (6, "dummy_reply", {"session_id": "sess-env", "prompt": "task reply"}),
            ):
                server.handle({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "tools/call",
                    "params": {
                        "name": tool_name,
                        "arguments": args,
                        "_meta": {
                            **codex_meta_a,
                            "io.modelcontextprotocol/tasks": True,
                        },
                    },
                })
                mcp_tid = frames[-1]["result"]["taskId"]
                server.handle({
                    "jsonrpc": "2.0",
                    "id": req_id + 100,
                    "method": "tools/call",
                    "params": {"name": "dummy_wait", "arguments": {"task_ids": [mcp_tid]}},
                })
                assert f"codex={thread_a}" in frames[-1]["result"]["content"][0]["text"]

            # Non-Codex caller does not set CODEX_THREAD_ID
            server.handle({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "clientInfo": {"name": "claude-code", "version": "2.1"},
                },
            })
            server.handle({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "dummy",
                    "arguments": {"prompt": "non-codex"},
                    "_meta": {"threadId": thread_a},
                },
            })
            assert "codex=<unset>" in frames[-1]["result"]["content"][0]["text"]

            # Codex initialize allows threadId without x-codex-turn-metadata
            server.handle({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "clientInfo": {"name": "codex-mcp-client", "version": "0.174.0"},
                },
            })
            server.handle({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "dummy",
                    "arguments": {"prompt": "codex-client"},
                    "_meta": {"threadId": thread_b},
                },
            })
            assert f"codex={thread_b}" in frames[-1]["result"]["content"][0]["text"]

            # 1-arg start_async_fn shim + custom popen_kw env merge + no leak afterwards
            shim_frames: List[Dict[str, Any]] = []
            script = tmp / "fake_cli.py"
            shim_server_box: List[core.McpSwarmServer] = []

            def _custom_popen_kw(**kw: Any) -> Dict[str, Any]:
                out = core.popen_kw(**kw)
                merged = dict(os.environ)
                merged["CUSTOM_FLAG"] = "yes"
                out["env"] = merged
                return out

            shim_hooks = core.RuntimeHooks(
                task_dir=tmp / "shim_tasks",
                worktree_base_dir=tmp / "shim_wts",
                branch_prefix="dummy-swarm",
                wait_min_timeout=1,
                poll_interval=0.1,
                popen_kw_fn=_custom_popen_kw,
                start_async_fn=lambda a: shim_server_box[0].tasks.start_async(a),
                send_fn=shim_frames.append,
            )
            shim_server = core.McpSwarmServer(DummyBackend(script), shim_hooks)
            shim_server_box.append(shim_server)

            shim_server.handle({
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {
                    "name": "dummy_async",
                    "arguments": {"prompt": "shim"},
                    "_meta": codex_meta_b,
                },
            })
            shim_tid = shim_frames[-1]["result"]["structuredContent"]["task_id"]
            shim_server.handle({
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {"name": "dummy_wait", "arguments": {"task_ids": [shim_tid]}},
            })
            shim_text = shim_frames[-1]["result"]["content"][0]["text"]
            assert f"codex={thread_b}" in shim_text
            assert "custom=yes" in shim_text

            # Subsequent call without Codex _meta must not see leaked CODEX_THREAD_ID
            shim_server.handle({
                "jsonrpc": "2.0",
                "id": 22,
                "method": "tools/call",
                "params": {
                    "name": "dummy_async",
                    "arguments": {"prompt": "shim-clean"},
                },
            })
            clean_tid = shim_frames[-1]["result"]["structuredContent"]["task_id"]
            shim_server.handle({
                "jsonrpc": "2.0",
                "id": 23,
                "method": "tools/call",
                "params": {"name": "dummy_wait", "arguments": {"task_ids": [clean_tid]}},
            })
            assert "codex=<unset>" in shim_frames[-1]["result"]["content"][0]["text"]

            # Rejected Codex metadata scrubs a stale ambient CODEX_THREAD_ID instead
            # of letting the child inherit the wrong parent thread.
            os.environ["CODEX_THREAD_ID"] = root_session
            server.handle({
                "jsonrpc": "2.0",
                "id": 30,
                "method": "tools/call",
                "params": {
                    "name": "dummy",
                    "arguments": {"prompt": "conflict"},
                    "_meta": conflict_meta,
                },
            })
            assert "codex=<unset>" in frames[-1]["result"]["content"][0]["text"]

            # Stateless server/discover must not cache clientInfo across requests,
            # and stateless 2026-07-28 calls must ignore stateful initialize state.
            os.environ.pop("CODEX_THREAD_ID", None)
            disc_dir = tmp / "disc"
            disc_dir.mkdir()
            discover_server, discover_frames = _make_server(disc_dir, echo_env_script)
            discover_server.handle({
                "jsonrpc": "2.0",
                "id": 40,
                "method": "server/discover",
                "params": {
                    "_meta": {
                        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                        "io.modelcontextprotocol/clientInfo": {
                            "name": "codex-mcp-client",
                            "version": "0.174.0",
                        },
                    }
                },
            })
            discover_server.handle({
                "jsonrpc": "2.0",
                "id": 41,
                "method": "tools/call",
                "params": {
                    "name": "dummy",
                    "arguments": {"prompt": "after-discover"},
                    "_meta": {"threadId": thread_a},
                },
            })
            assert "codex=<unset>" in discover_frames[-1]["result"]["content"][0]["text"]

            # Stateful Codex initialize must not bleed into a stateless 2026-07-28 call
            # that omits clientInfo and x-codex-turn-metadata.
            server.handle({
                "jsonrpc": "2.0",
                "id": 42,
                "method": "tools/call",
                "params": {
                    "name": "dummy",
                    "arguments": {"prompt": "stateless-no-codex-meta"},
                    "_meta": {
                        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                        "threadId": thread_a,
                    },
                },
            })
            assert "codex=<unset>" in frames[-1]["result"]["content"][0]["text"]
    finally:
        if saved_env is not None:
            os.environ["CODEX_THREAD_ID"] = saved_env
        else:
            os.environ.pop("CODEX_THREAD_ID", None)


def _run_all() -> int:
    tests = [
        fn for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    passed, failed = 0, []
    for fn in tests:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except Exception as exc:
            print(f"  FAIL  {fn.__name__}: {exc}")
            failed.append((fn.__name__, exc))
    print(f"\n{passed} passed, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run_all())
