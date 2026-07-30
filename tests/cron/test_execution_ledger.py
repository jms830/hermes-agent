"""Durable cron execution-ledger behavior."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock


def _point_ledger(monkeypatch, tmp_path):
    import cron.executions as executions

    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    return executions


def test_execution_transitions_are_durable(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)

    claimed = executions.create_execution("job-1", source="builtin")
    assert claimed["status"] == "claimed"
    assert claimed["claimed_at"]
    assert claimed["started_at"] is None
    assert claimed["finished_at"] is None

    running = executions.mark_execution_running(claimed["id"])
    assert running["status"] == "running"
    assert running["started_at"]

    completed = executions.finish_execution(claimed["id"], success=True)
    assert completed["status"] == "completed"
    assert completed["finished_at"]
    assert completed["error"] is None

    persisted = executions.list_executions(job_id="job-1")
    assert persisted == [completed]


def test_terminal_execution_cannot_be_rewritten(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    record = executions.create_execution("immutable", source="builtin")
    executions.mark_execution_running(record["id"])
    executions.finish_execution(record["id"], success=True)

    assert executions.finish_execution(
        record["id"], success=False, error="late writer"
    ) is None
    assert executions.latest_execution("immutable")["status"] == "completed"


def test_retention_bounds_terminal_history_but_preserves_inflight(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    monkeypatch.setattr(executions, "MAX_TERMINAL_EXECUTIONS", 3)
    inflight = executions.create_execution("live", source="builtin")
    executions.mark_execution_running(inflight["id"])
    for index in range(8):
        row = executions.create_execution(f"done-{index}", source="builtin")
        executions.finish_execution(row["id"], success=True)

    records = executions.list_executions(limit=100)
    assert len([row for row in records if row["status"] == "completed"]) == 3
    assert executions.latest_execution("live")["status"] == "running"


def test_corrupt_store_fails_closed_without_overwrite(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    executions.EXECUTIONS_FILE.parent.mkdir(parents=True)
    executions.EXECUTIONS_FILE.write_bytes(b"not a sqlite database")

    with __import__("pytest").raises(sqlite3.DatabaseError):
        executions.create_execution("new", source="builtin")
    assert executions.EXECUTIONS_FILE.read_bytes() == b"not a sqlite database"


def test_execution_history_is_paginated(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    ids = []
    for _index in range(5):
        row = executions.create_execution("paged", source="builtin")
        executions.finish_execution(row["id"], success=True)
        ids.append(row["id"])

    first = executions.list_executions(job_id="paged", limit=2)
    second = executions.list_executions(
        job_id="paged", limit=2, before_claimed_at=first[-1]["claimed_at"]
    )
    assert [row["id"] for row in first] == list(reversed(ids))[:2]
    assert set(row["id"] for row in first).isdisjoint(row["id"] for row in second)


def test_cron_runs_cli_prints_execution_history(monkeypatch, tmp_path, capsys):
    executions = _point_ledger(monkeypatch, tmp_path)
    row = executions.create_execution("cli-job", source="builtin")
    executions.finish_execution(row["id"], success=False, error="boom")
    from hermes_cli.cron import cron_runs

    cron_runs("cli-job", limit=10)

    output = capsys.readouterr().out
    assert row["id"] in output
    assert "failed" in output
    assert "boom" in output


def test_quick_backup_includes_execution_ledger():
    from hermes_cli.backup import _QUICK_STATE_FILES

    assert "cron/executions.db" in _QUICK_STATE_FILES


def test_failed_execution_keeps_error(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)

    record = executions.create_execution("job-2", source="external")
    failed = executions.finish_execution(record["id"], success=False, error="provider exploded")

    assert failed["status"] == "failed"
    assert failed["error"] == "provider exploded"


def test_recovery_does_not_mark_live_process_execution_unknown(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    record = executions.create_execution("still-live", source="builtin")
    executions.mark_execution_running(record["id"])

    assert executions.recover_interrupted_executions() == 0
    assert executions.latest_execution("still-live")["status"] == "running"


def test_recovery_does_not_mark_other_live_owner_unknown(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    record = executions.create_execution("other-live", source="builtin")
    with sqlite3.connect(executions.EXECUTIONS_FILE) as conn:
        conn.execute(
            "UPDATE executions SET process_id=?, pid=? WHERE id=?",
            ("another-import", os.getpid(), record["id"]),
        )

    assert executions.recover_interrupted_executions() == 0
    assert executions.latest_execution("other-live")["status"] == "claimed"


def test_recovery_rejects_recycled_pid(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    record = executions.create_execution("recycled", source="builtin")
    with sqlite3.connect(executions.EXECUTIONS_FILE) as conn:
        conn.execute(
            "UPDATE executions SET process_id=?, process_started_at=? WHERE id=?",
            ("old-import", -1, record["id"]),
        )

    assert executions.recover_interrupted_executions() == 1
    assert executions.latest_execution("recycled")["status"] == "unknown"


def test_restart_marks_interrupted_execution_unknown_without_requeue(tmp_path):
    """Real temp-HERMES_HOME subprocess restart: in-flight is audit-only unknown."""
    home = tmp_path / "home"
    repo = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["HERMES_HOME"] = str(home)
    env["PYTHONPATH"] = str(repo)

    create = subprocess.run(
        [
            sys.executable,
            "-c",
            "from cron.executions import create_execution, mark_execution_running; "
            "r=create_execution('restart-job', source='builtin'); "
            "mark_execution_running(r['id']); print(r['id'])",
        ],
        cwd=repo,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    execution_id = create.stdout.strip()

    recover = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json; from cron.executions import recover_interrupted_executions, list_executions; "
            "print(recover_interrupted_executions()); "
            "print(json.dumps(list_executions(job_id='restart-job'))) ",
        ],
        cwd=repo,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    lines = recover.stdout.strip().splitlines()
    assert lines[0] == "1"
    records = json.loads(lines[1])
    assert len(records) == 1
    assert records[0]["id"] == execution_id
    assert records[0]["status"] == "unknown"
    assert records[0]["finished_at"]
    assert "restart" in records[0]["error"].lower()
    # Recovery only classifies the old attempt. It must not manufacture a new
    # claimed record (which would imply an automatic retry).
    assert [r["status"] for r in records] == ["unknown"]


def test_generic_submit_failure_finishes_attempt_and_releases_guard(monkeypatch):
    import cron.scheduler as scheduler

    class BrokenPool:
        def submit(self, _callable):
            raise ValueError("executor rejected")

    finished = []
    monkeypatch.setattr(
        scheduler, "create_execution",
        lambda *_args, **_kwargs: {"id": "exec-submit-fail"},
    )
    monkeypatch.setattr(
        scheduler, "finish_execution",
        lambda execution_id, **kwargs: finished.append((execution_id, kwargs)),
    )
    monkeypatch.setattr(scheduler, "get_due_jobs", lambda: [{"id": "submit-fail"}])
    monkeypatch.setattr(scheduler, "advance_next_run", lambda _job_id: None)
    monkeypatch.setattr(scheduler, "_get_parallel_pool", lambda _workers: BrokenPool())

    assert scheduler.tick(verbose=False, sync=False) == 0
    assert finished == [
        ("exec-submit-fail", {
            "success": False,
            "error": "Executor dispatch failed: executor rejected",
        })
    ]
    assert "submit-fail" not in scheduler.get_running_job_ids()


def test_run_one_job_records_running_then_terminal(monkeypatch):
    import cron.scheduler as scheduler

    events = []
    monkeypatch.setattr(
        scheduler,
        "mark_execution_running",
        lambda execution_id: events.append(("running", execution_id)),
        raising=False,
    )
    monkeypatch.setattr(
        scheduler,
        "finish_execution",
        lambda execution_id, **kwargs: events.append(("finish", execution_id, kwargs)),
        raising=False,
    )
    monkeypatch.setattr(scheduler, "claim_dispatch", lambda _job_id: True)
    monkeypatch.setattr(
        scheduler,
        "run_job",
        lambda job, *, defer_agent_teardown=None, execution_id=None: (True, "output", "response", None),
    )
    monkeypatch.setattr(scheduler, "save_job_output", lambda *_args: None)
    monkeypatch.setattr(scheduler, "_deliver_result", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(scheduler, "mark_job_run", lambda *_args, **_kwargs: None)

    assert scheduler.run_one_job({"id": "job-3", "execution_id": "exec-3"}) is True
    assert events[0] == ("running", "exec-3")
    assert events[-1][0:2] == ("finish", "exec-3")
    assert events[-1][2]["success"] is True


def test_provider_start_recovers_interrupted_records_before_tick(monkeypatch):
    import cron.scheduler_provider as provider

    events = []
    stop = __import__("threading").Event()
    stop.set()
    monkeypatch.setattr(
        "cron.executions.recover_interrupted_executions",
        lambda: events.append("recover") or 0,
        raising=False,
    )
    monkeypatch.setattr("cron.jobs.record_ticker_heartbeat", lambda **_kwargs: events.append("heartbeat"))

    provider.InProcessCronScheduler().start(stop, interval=1)

    assert events[:2] == ["recover", "heartbeat"]


def test_external_provider_start_recovers_interrupted_records(monkeypatch):
    from plugins.cron_providers.chronos import ChronosCronScheduler

    provider = ChronosCronScheduler()
    provider._client = type("Client", (), {"arm": lambda self, **kwargs: None})()
    events = []
    monkeypatch.setattr(
        "cron.executions.recover_interrupted_executions",
        lambda: events.append("recover") or 0,
    )
    monkeypatch.setattr(provider, "reconcile", lambda: events.append("reconcile"))

    provider.start(__import__("threading").Event())

    assert events == ["recover", "reconcile"]


class _TrackingConnection:
    """Delegates to a real sqlite3.Connection while recording close() calls.

    sqlite3.Connection is a static C type: it has no per-instance __dict__
    and its class methods can't be monkeypatched, so open/close tracking is
    done via a delegating wrapper returned in place of the real connection.
    """

    def __init__(self, real, closed_ids):
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "_closed_ids", closed_ids)

    def close(self):
        self._closed_ids.append(id(self._real))
        self._real.close()

    def __enter__(self):
        self._real.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._real.__exit__(exc_type, exc, tb)

    def __getattr__(self, name):
        return getattr(self._real, name)

    def __setattr__(self, name, value):
        setattr(self._real, name, value)


def _count_open_connections(executions, monkeypatch):
    """Wrap sqlite3.connect to track open/close balance for the ledger module."""
    opened_ids = []
    closed_ids = []
    real_connect = sqlite3.connect

    def tracking_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        opened_ids.append(id(conn))
        return _TrackingConnection(conn, closed_ids)

    monkeypatch.setattr(executions.sqlite3, "connect", tracking_connect)
    return opened_ids, closed_ids


def test_ledger_operations_close_every_connection(monkeypatch, tmp_path):
    """Regression for #69567: every ledger call must close its connection
    deterministically instead of relying on garbage collection."""
    executions = _point_ledger(monkeypatch, tmp_path)
    opened, closed = _count_open_connections(executions, monkeypatch)

    record = executions.create_execution("leak-check", source="builtin")
    executions.mark_execution_running(record["id"])
    executions.finish_execution(record["id"], success=True)
    executions.list_executions(job_id="leak-check")
    executions.latest_executions(["leak-check"])
    executions.recover_interrupted_executions()

    assert len(opened) == 6
    assert len(closed) == 6
    assert set(opened) == set(closed)


def test_early_return_still_closes_connection(monkeypatch, tmp_path):
    """mark_execution_running returns None mid-block on a bad transition;
    the connection must still be closed rather than leaked."""
    executions = _point_ledger(monkeypatch, tmp_path)
    opened, closed = _count_open_connections(executions, monkeypatch)

    assert executions.mark_execution_running("does-not-exist") is None

    assert len(opened) == 1
    assert len(closed) == 1


def test_exception_during_operation_still_closes_connection(monkeypatch, tmp_path):
    """A failing statement inside the transaction must roll back and close,
    not leak the connection."""
    executions = _point_ledger(monkeypatch, tmp_path)
    opened, closed = _count_open_connections(executions, monkeypatch)

    with __import__("pytest").raises(sqlite3.IntegrityError):
        with executions._transaction() as conn:
            conn.execute(
                "INSERT INTO executions (id, job_id, source, process_id, pid, "
                "status, claimed_at) VALUES ('x', 'x', 'x', 'x', 1, 'bogus-status', 'now')"
            )

    assert len(opened) == 1
    assert len(closed) == 1


def test_schema_init_failure_still_closes_connection(monkeypatch, tmp_path):
    """If PRAGMA/DDL setup in _connect() fails after sqlite3.connect()
    succeeds, the partially-initialized connection must still be closed."""
    executions = _point_ledger(monkeypatch, tmp_path)
    opened_ids = []
    closed_ids = []
    real_connect = sqlite3.connect

    class _FailingSchemaConnection(_TrackingConnection):
        def execute(self, sql, *args, **kwargs):
            if "CREATE TABLE" in sql:
                raise sqlite3.OperationalError("simulated schema init failure")
            return self._real.execute(sql, *args, **kwargs)

    def tracking_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        opened_ids.append(id(conn))
        return _FailingSchemaConnection(conn, closed_ids)

    monkeypatch.setattr(executions.sqlite3, "connect", tracking_connect)

    with __import__("pytest").raises(sqlite3.OperationalError):
        executions.create_execution("init-fail", source="builtin")

    assert len(opened_ids) == 1
    assert len(closed_ids) == 1


def test_job_listing_exposes_latest_execution(monkeypatch, tmp_path):
    import cron.jobs as jobs

    monkeypatch.setattr(jobs, "CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr(jobs, "JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr(jobs, "OUTPUT_DIR", tmp_path / "cron" / "output")
    executions = _point_ledger(monkeypatch, tmp_path)

    job = jobs.create_job(prompt="audit me", schedule="every 1h", name="audit")
    record = executions.create_execution(job["id"], source="builtin")
    executions.mark_execution_running(record["id"])

    listed = jobs.list_jobs(include_disabled=True)
    assert listed[0]["latest_execution"]["id"] == record["id"]
    assert listed[0]["latest_execution"]["status"] == "running"


def test_legacy_schema_migration_preserves_existing_row(monkeypatch, tmp_path):
    """A pre-upgrade executions.db (no session_id column) gains the column
    without losing its existing row, the first time the ledger is touched."""
    executions = _point_ledger(monkeypatch, tmp_path)
    executions.EXECUTIONS_FILE.parent.mkdir(parents=True)
    with sqlite3.connect(executions.EXECUTIONS_FILE) as conn:
        conn.execute(
            """CREATE TABLE executions (
                 id TEXT PRIMARY KEY,
                 job_id TEXT NOT NULL,
                 source TEXT NOT NULL,
                 process_id TEXT NOT NULL,
                 pid INTEGER NOT NULL,
                 process_started_at INTEGER,
                 status TEXT NOT NULL CHECK(status IN
                   ('claimed','running','completed','failed','unknown')),
                 claimed_at TEXT NOT NULL,
                 started_at TEXT,
                 finished_at TEXT,
                 error TEXT
               )"""
        )
        conn.execute(
            """INSERT INTO executions
               (id, job_id, source, process_id, pid, process_started_at,
                status, claimed_at, started_at, finished_at, error)
               VALUES ('legacy-1', 'legacy-job', 'builtin', 'old-proc', 1, 1000,
                       'completed', '2020-01-01T00:00:00', '2020-01-01T00:00:01',
                       '2020-01-01T00:00:02', NULL)"""
        )
        conn.commit()

    columns_before = {
        row[1] for row in
        sqlite3.connect(executions.EXECUTIONS_FILE).execute("PRAGMA table_info(executions)")
    }
    assert "session_id" not in columns_before

    records = executions.list_executions(job_id="legacy-job")
    assert len(records) == 1
    assert records[0]["id"] == "legacy-1"
    assert records[0]["session_id"] is None

    columns_after = {
        row[1] for row in
        sqlite3.connect(executions.EXECUTIONS_FILE).execute("PRAGMA table_info(executions)")
    }
    assert "session_id" in columns_after


def test_fresh_execution_has_null_session_id(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    record = executions.create_execution("fresh-job", source="builtin")
    assert record["session_id"] is None
    assert executions.latest_execution("fresh-job")["session_id"] is None


def test_link_execution_session_persists_and_lists(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    record = executions.create_execution("link-job", source="builtin")

    linked = executions.link_execution_session(record["id"], "session-abc")
    assert linked["session_id"] == "session-abc"

    assert executions.latest_execution("link-job")["session_id"] == "session-abc"
    listed = executions.list_executions(job_id="link-job")
    assert listed[0]["session_id"] == "session-abc"


def test_link_execution_session_same_id_relink_is_idempotent(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    record = executions.create_execution("idempotent-job", source="builtin")

    first = executions.link_execution_session(record["id"], "session-abc")
    second = executions.link_execution_session(record["id"], "session-abc")

    assert first["session_id"] == "session-abc"
    assert second["session_id"] == "session-abc"


def test_link_execution_session_conflicting_id_does_not_overwrite(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    record = executions.create_execution("conflict-job", source="builtin")

    executions.link_execution_session(record["id"], "session-first")
    result = executions.link_execution_session(record["id"], "session-second")

    assert result is None
    assert executions.latest_execution("conflict-job")["session_id"] == "session-first"


def test_link_execution_session_missing_execution_returns_none(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    assert executions.link_execution_session("does-not-exist", "session-x") is None


def test_recovery_preserves_null_or_exact_session_link(monkeypatch, tmp_path):
    """restart recovery only classifies status; it must neither invent a
    session link nor clear one that was already recorded exactly."""
    executions = _point_ledger(monkeypatch, tmp_path)
    unlinked = executions.create_execution("no-link-job", source="builtin")
    linked = executions.create_execution("linked-job", source="builtin")
    executions.link_execution_session(linked["id"], "session-exact")

    with sqlite3.connect(executions.EXECUTIONS_FILE) as conn:
        conn.execute(
            "UPDATE executions SET process_id=?, process_started_at=? WHERE id IN (?, ?)",
            ("stale-owner", -1, unlinked["id"], linked["id"]),
        )

    assert executions.recover_interrupted_executions() == 2

    recovered_unlinked = executions.latest_execution("no-link-job")
    assert recovered_unlinked["status"] == "unknown"
    assert recovered_unlinked["session_id"] is None

    recovered_linked = executions.latest_execution("linked-job")
    assert recovered_linked["status"] == "unknown"
    assert recovered_linked["session_id"] == "session-exact"


def test_run_one_job_passes_execution_id_into_run_job(monkeypatch):
    """run_one_job must hand its (already-claimed) execution_id to run_job
    so run_job can stamp the ledger with the session it constructs."""
    import cron.scheduler as scheduler

    captured = {}
    monkeypatch.setattr(
        scheduler, "mark_execution_running", lambda _execution_id: None, raising=False,
    )
    monkeypatch.setattr(
        scheduler, "finish_execution", lambda *_args, **_kwargs: None, raising=False,
    )
    monkeypatch.setattr(scheduler, "claim_dispatch", lambda _job_id: True)

    def fake_run_job(job, *, defer_agent_teardown=None, execution_id=None):
        captured["execution_id"] = execution_id
        return True, "output", "response", None

    monkeypatch.setattr(scheduler, "run_job", fake_run_job)
    monkeypatch.setattr(scheduler, "save_job_output", lambda *_args: None)
    monkeypatch.setattr(scheduler, "_deliver_result", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(scheduler, "mark_job_run", lambda *_args, **_kwargs: None)

    assert scheduler.run_one_job({"id": "job-wire", "execution_id": "exec-wire"}) is True
    assert captured["execution_id"] == "exec-wire"


def _patch_run_job_agent_dependencies(monkeypatch, scheduler, tmp_path):
    """Shared plumbing mocks so run_job's default (LLM) path can execute to
    completion against a fake agent — no real model, no real session store,
    no real provider resolution. Mirrors tests/cron/test_scheduler.py's
    proven run_job() harness (module-qualified patch targets, not the
    late-import local names)."""
    monkeypatch.setattr(scheduler, "_hermes_home", tmp_path)
    monkeypatch.setattr(scheduler, "_resolve_origin", lambda _job: None)
    monkeypatch.setattr("hermes_state.SessionDB", lambda *_a, **_k: MagicMock())
    monkeypatch.setattr(
        "hermes_cli.env_loader.load_hermes_dotenv", lambda **_k: None, raising=False,
    )
    monkeypatch.setattr(
        "hermes_cli.env_loader.reset_secret_source_cache", lambda: None, raising=False,
    )
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **_k: {
            "api_key": "***",
            "base_url": "https://example.invalid/v1",
            "provider": "openrouter",
            "api_mode": "chat_completions",
        },
    )


def test_run_job_stamps_execution_session_on_success(monkeypatch, tmp_path):
    import cron.scheduler as scheduler

    executions = _point_ledger(monkeypatch, tmp_path)
    job = {"id": "session-success-job", "name": "ok", "prompt": "hello"}
    execution = executions.create_execution(job["id"], source="direct")

    _patch_run_job_agent_dependencies(monkeypatch, scheduler, tmp_path)
    mock_agent = MagicMock()
    mock_agent.run_conversation.return_value = {
        "final_response": "all good",
        "completed": True,
    }
    monkeypatch.setattr("run_agent.AIAgent", MagicMock(return_value=mock_agent))

    success, _output, final_response, _error = scheduler.run_job(
        job, execution_id=execution["id"]
    )

    assert success is True
    assert final_response == "all good"
    row = executions.latest_execution(job["id"])
    assert row["session_id"] is not None
    assert row["session_id"].startswith(f"cron_{job['id']}_")


def test_run_job_stamps_execution_session_on_failure(monkeypatch, tmp_path):
    import cron.scheduler as scheduler

    executions = _point_ledger(monkeypatch, tmp_path)
    job = {"id": "session-fail-job", "name": "bad", "prompt": "do something"}
    execution = executions.create_execution(job["id"], source="direct")

    _patch_run_job_agent_dependencies(monkeypatch, scheduler, tmp_path)
    mock_agent = MagicMock()
    mock_agent.run_conversation.return_value = {
        "final_response": "API call failed after 3 retries: Request timed out.",
        "failed": True,
        "completed": False,
        "error": "API call failed after 3 retries: Request timed out.",
    }
    monkeypatch.setattr("run_agent.AIAgent", MagicMock(return_value=mock_agent))

    success, _output, _final_response, error = scheduler.run_job(
        job, execution_id=execution["id"]
    )

    assert success is False
    assert error is not None and "API call failed" in error
    row = executions.latest_execution(job["id"])
    assert row["session_id"] is not None
    assert row["session_id"].startswith(f"cron_{job['id']}_")


def test_run_job_no_agent_missing_script_leaves_session_null(monkeypatch, tmp_path):
    """The no_agent short-circuit returns before a cron session is ever
    constructed, so a durable execution row it's given stays unlinked."""
    import cron.scheduler as scheduler

    executions = _point_ledger(monkeypatch, tmp_path)
    job = {"id": "no-agent-job", "no_agent": True}
    execution = executions.create_execution(job["id"], source="direct")

    success, _doc, _output, error = scheduler.run_job(job, execution_id=execution["id"])

    assert success is False
    assert error is not None and "no script is set" in error
    assert executions.latest_execution(job["id"])["session_id"] is None


def test_run_job_prompt_blocked_leaves_session_null(monkeypatch, tmp_path):
    """A prompt the injection scanner refuses never reaches session
    construction, so the ledger row it's given stays unlinked."""
    import cron.scheduler as scheduler

    executions = _point_ledger(monkeypatch, tmp_path)
    job = {"id": "blocked-job", "name": "blocked", "prompt": "innocuous"}
    execution = executions.create_execution(job["id"], source="direct")

    monkeypatch.setattr(scheduler, "_hermes_home", tmp_path)
    monkeypatch.setattr("hermes_state.SessionDB", lambda *_a, **_k: MagicMock())

    def _raise_blocked(*_args, **_kwargs):
        raise scheduler.CronPromptInjectionBlocked("simulated block")

    monkeypatch.setattr(scheduler, "_build_job_prompt", _raise_blocked)

    success, _doc, _final, error = scheduler.run_job(job, execution_id=execution["id"])

    assert success is False
    assert error is not None and "simulated block" in error
    assert executions.latest_execution(job["id"])["session_id"] is None
