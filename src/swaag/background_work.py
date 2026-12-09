"""Explicitly authorized idle work on the existing durable orchestration graph."""
from __future__ import annotations

import re
import sqlite3
import time
from contextlib import ExitStack, contextmanager

from swaag.history import HistoryStore
from swaag.session_lock import session_control_lock
from swaag.utils import stable_json_dumps, utc_now_iso, validate_storage_identifier


class BackgroundAuthorizationError(ValueError):
    """The original backlog authority cannot currently be verified."""


@contextmanager
def _authorization_source(root, session_id, sequence, expected_hash=None):
    """Bind the exact canonical source under its existing control lock.

    This verifies provenance, not semantic user intent. It is not a
    barrier against arbitrary external filesystem edits.
    """
    with ExitStack() as stack:
        try:
            validate_storage_identifier(session_id, label="authorization_session_id")
            if type(sequence) is not int or sequence < 1:
                raise ValueError("invalid authorization sequence")
            if expected_hash is not None and (
                    not isinstance(expected_hash, str)
                    or re.fullmatch(r"[a-f0-9]{64}", expected_hash) is None):
                raise ValueError("invalid authorization digest")
            history = HistoryStore(root, write_projections=False)
            stack.enter_context(session_control_lock(history, session_id))
            events = list(history.iter_history(session_id,
                start_sequence=sequence, end_sequence=sequence))
            if len(events) != 1 or events[0].event_type != "message_added":
                raise ValueError("authorization source is absent or not a message")
            event = events[0]
            message = event.payload.get("message", {})
            if (not isinstance(message, dict) or message.get("role") != "user"
                    or not isinstance(message.get("content"), str)
                    or not message["content"].strip()
                    or expected_hash is not None and event.hash != expected_hash):
                raise ValueError("authorization source does not match the recorded user message")
            history._require_not_deletion_candidate()
        except (OSError, sqlite3.Error, RuntimeError, ValueError, TypeError, KeyError):
            raise BackgroundAuthorizationError(
                "Background authorization source is unverified") from None
        yield event


def _receipt_matches(connection, row, *, dispatched=False):
    """Compare the durable row with its latest separately recorded lifecycle events."""
    plan_id = row["plan_id"]
    latest = connection.execute(
        """SELECT event_type,payload_json FROM orchestration_events
           WHERE plan_id=? AND event_type IN
           ('background_work_enqueued','background_work_canceled',
            'background_work_held','background_work_dispatched','background_work_dispatch_blocked')
           ORDER BY sequence DESC LIMIT ?""",
        (plan_id, 2 if dispatched else 1),
    ).fetchall()
    expected = {
        "authorized_revision": row["authorized_revision"],
        "authorization_session_id": row["authorization_session_id"],
        "authorization_event_sequence": row["authorization_event_sequence"],
        "authorization_event_hash": row["authorization_event_hash"],
    }
    if dispatched:
        return (len(latest)==2 and latest[0]["event_type"]=="background_work_dispatched"
                and latest[0]["payload_json"]==stable_json_dumps({
                    "authorized_revision":row["authorized_revision"]})
                and latest[1]["event_type"]=="background_work_enqueued"
                and latest[1]["payload_json"]==stable_json_dumps(expected))
    return (len(latest)==1 and latest[0]["event_type"]=="background_work_enqueued"
            and latest[0]["payload_json"]==stable_json_dumps(expected))


def _prior_dispatch(connection, plan_id):
    return connection.execute(
        """SELECT 1 FROM orchestration_events WHERE plan_id=?
           AND event_type IN ('background_work_dispatched','background_work_dispatch_blocked')
           LIMIT 1""",(plan_id,)).fetchone() is not None


def _backlog_history_exists(connection, plan_id):
    return connection.execute(
        """SELECT 1 FROM orchestration_events WHERE plan_id=?
           AND event_type IN ('background_work_enqueued','background_work_canceled',
            'background_work_held','background_work_dispatched','background_work_dispatch_blocked')
           LIMIT 1""",(plan_id,)).fetchone() is not None


def _canceled_queue_verified(connection, plan_id):
    latest=connection.execute(
        """SELECT event_type,payload_json FROM orchestration_events WHERE plan_id=?
           AND event_type IN ('background_work_enqueued','background_work_canceled',
            'background_work_held','background_work_dispatched','background_work_dispatch_blocked')
           ORDER BY sequence DESC LIMIT 1""",(plan_id,)).fetchone()
    return (latest is not None and latest["event_type"]=="background_work_canceled"
            and latest["payload_json"]=="{}" and not _prior_dispatch(connection,plan_id))


def _block_dispatched(store, item):
    """Fence new starts without erasing or replaying a prior dispatch receipt."""
    with store._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row=connection.execute("SELECT * FROM orchestration_backlog WHERE plan_id=?",
                               (item["plan_id"],)).fetchone()
        if row is not None and dict(row)==item and row["state"]=="dispatched":
            connection.execute(
                "UPDATE orchestration_backlog SET state='dispatch_blocked',updated_at=? WHERE plan_id=?",
                (utc_now_iso(), item["plan_id"]))
            store._event(connection,item["plan_id"],"background_work_dispatch_blocked",
                         {"reason":"original authorization unverified; no further worker starts"})


def background_start_allowed(store, plan_id):
    """Revalidate a previously dispatched backlog before any new worker admission.

    Ordinary explicitly started plans have no backlog receipt. Canceled
    queued entries may be explicitly started as before. A dispatch-blocked
    entry is not a new backlog item and requires manual reconciliation.
    """
    with store._connect() as connection:
        row=connection.execute("SELECT * FROM orchestration_backlog WHERE plan_id=?",
                               (plan_id,)).fetchone()
        if row is None:
            return not _backlog_history_exists(connection,plan_id)
        if row["state"]=="canceled":
            return _canceled_queue_verified(connection,plan_id)
        item=dict(row)
    if item["state"]!="dispatched":
        return False
    try:
        with _authorization_source(store.path.parent, item["authorization_session_id"],
                item["authorization_event_sequence"], item["authorization_event_hash"]):
            with store._connect() as connection:
                current=connection.execute("SELECT * FROM orchestration_backlog WHERE plan_id=?",
                                           (plan_id,)).fetchone()
                if current is None or dict(current)!=item:
                    return False
                plan=connection.execute("SELECT status FROM orchestration_plans WHERE plan_id=?",
                                        (plan_id,)).fetchone()
                if plan is not None and plan["status"]=="active" and _receipt_matches(connection,item,dispatched=True):
                    return True
    except BackgroundAuthorizationError:
        pass
    _block_dispatched(store,item)
    return False


class BackgroundWork:
    def __init__(self, manager, *, mode="finish_only", max_pending=128, foreground_busy=None,
                 idea_generator=None, autonomous_idea_interval_seconds=300.0):
        if mode not in {"finish_only", "authorized_backlog", "autonomous_continue"}:
            raise ValueError("background work mode must be finish_only, authorized_backlog, or autonomous_continue")
        if isinstance(max_pending, bool) or not isinstance(max_pending, int) or max_pending < 1:
            raise ValueError("background work max_pending must be positive")
        self.manager = manager
        self.store = manager.store
        self.mode = mode
        self.max_pending = max_pending
        self.foreground_busy = foreground_busy or self._workers_busy
        self.idea_generator = idea_generator
        self.autonomous_idea_interval_seconds = float(autonomous_idea_interval_seconds)
        if self.autonomous_idea_interval_seconds <= 0:
            raise ValueError("autonomous idea interval must be positive")
        self._next_autonomous_idea_time = 0.0

    def _workers_busy(self):
        return any(manager.store.list(statuses={"queued", "working", "cancellation_requested", "input_required"})
                   for manager in self.manager.worker_managers.values())

    def list(self):
        with self.store._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM orchestration_backlog WHERE state IN ('pending','held','dispatch_blocked') ORDER BY created_at,plan_id"
            ).fetchall()
        return [dict(row) for row in rows]

    def enqueue(self, plan_id, *, authorization_session_id, authorization_event_sequence):
        """The caller/model interprets authorization; code verifies its exact provenance.

        No natural-language phrase is treated as automatic permission. The complete
        plan revision is frozen; subsequent plan changes require renewed authorization.
        """
        # Do not perform route/plan validation for a missing user source.
        # Release the short source lock before that validation, then recheck
        # the same exact hash while the final queue transaction is committed.
        with _authorization_source(self.store.path.parent, authorization_session_id,
                                   authorization_event_sequence) as original:
            expected_hash=original.hash
        validation = self.manager.validate_plan(plan_id)
        if not validation["valid"] or not validation["node_count"]:
            raise ValueError("background plan must be nonempty and valid before enqueue")
        with _authorization_source(self.store.path.parent, authorization_session_id,
                                   authorization_event_sequence, expected_hash) as event:
            with self.store._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                plan = connection.execute("SELECT * FROM orchestration_plans WHERE plan_id=?",(plan_id,)).fetchone()
                if plan is None or plan["status"] != "draft":
                    raise ValueError("only an unstarted draft plan can enter the background backlog")
                if plan["revision"] != validation["revision"]:
                    raise ValueError("plan changed during background authorization; review the current plan")
                if connection.execute("SELECT 1 FROM orchestration_nodes WHERE plan_id=? AND worker_id IS NOT NULL",(plan_id,)).fetchone():
                    raise ValueError("background plans must not already have bound workers")
                previous = connection.execute("SELECT * FROM orchestration_backlog WHERE plan_id=?",(plan_id,)).fetchone()
                if (_prior_dispatch(connection,plan_id)
                        or previous is not None and previous["state"] in {"dispatched","dispatch_blocked"}):
                    raise ValueError("a prior background dispatch cannot be queued again")
                if previous is None and _backlog_history_exists(connection,plan_id):
                    raise ValueError("original backlog receipt is missing")
                if previous is not None and previous["state"]=="canceled" and not _canceled_queue_verified(connection,plan_id):
                    raise ValueError("original backlog cancellation is unverified")
                if previous is not None and previous["state"] == "pending":
                    if (previous["authorized_revision"] == plan["revision"]
                        and previous["authorization_session_id"] == authorization_session_id
                        and previous["authorization_event_sequence"] == authorization_event_sequence
                        and previous["authorization_event_hash"] == event.hash
                        and _receipt_matches(connection,previous)):
                        return dict(previous)
                    raise ValueError("cancel the queued authorization before replacing it")
                count = connection.execute("SELECT COUNT(*) FROM orchestration_backlog WHERE state IN ('pending','held')").fetchone()[0]
                if count >= self.max_pending and (previous is None or previous["state"] != "held"):
                    raise ValueError("background backlog capacity reached; no work was discarded")
                now = utc_now_iso()
                connection.execute("""INSERT INTO orchestration_backlog
                    (plan_id,state,authorized_revision,authorization_session_id,authorization_event_sequence,
                    authorization_event_hash,created_at,updated_at)
                    VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(plan_id) DO UPDATE SET
                    state=excluded.state,authorized_revision=excluded.authorized_revision,
                    authorization_session_id=excluded.authorization_session_id,
                    authorization_event_sequence=excluded.authorization_event_sequence,
                    authorization_event_hash=excluded.authorization_event_hash,
                    created_at=excluded.created_at,updated_at=excluded.updated_at""",
                    (plan_id,"pending",plan["revision"],authorization_session_id,authorization_event_sequence,
                     event.hash,now,now))
                self.store._event(connection,plan_id,"background_work_enqueued",{
                    "authorized_revision":plan["revision"],"authorization_session_id":authorization_session_id,
                    "authorization_event_sequence":authorization_event_sequence,"authorization_event_hash":event.hash})
                row=connection.execute("SELECT * FROM orchestration_backlog WHERE plan_id=?",(plan_id,)).fetchone()
        return dict(row)

    def _hold_pending(self, item, reason):
        with self.store._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current=connection.execute("SELECT * FROM orchestration_backlog WHERE plan_id=?",(item["plan_id"],)).fetchone()
            if current is not None and dict(current)==item and current["state"]=="pending":
                connection.execute("UPDATE orchestration_backlog SET state='held',updated_at=? WHERE plan_id=?",
                                   (utc_now_iso(),item["plan_id"]))
                self.store._event(connection,item["plan_id"],"background_work_held",{"reason":reason})

    def _claim_pending(self, item):
        plan_id=item["plan_id"]
        with self.store._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current=connection.execute("SELECT * FROM orchestration_backlog WHERE plan_id=?",(plan_id,)).fetchone()
            plan=connection.execute("SELECT * FROM orchestration_plans WHERE plan_id=?",(plan_id,)).fetchone()
            if current is None or dict(current)!=item or current["state"]!="pending":
                return False
            if connection.execute("SELECT 1 FROM orchestration_plans WHERE status='active' LIMIT 1").fetchone():
                return None
            reason=None
            if (plan is None or plan["status"]!="draft" or plan["revision"]!=current["authorized_revision"]
                    or connection.execute("SELECT 1 FROM orchestration_nodes WHERE plan_id=? AND worker_id IS NOT NULL",(plan_id,)).fetchone()):
                reason="plan changed since authorization"
            elif _prior_dispatch(connection,plan_id) or not _receipt_matches(connection,current):
                reason="original enqueue receipt unverified"
            if reason:
                connection.execute("UPDATE orchestration_backlog SET state='held',updated_at=? WHERE plan_id=?",(utc_now_iso(),plan_id))
                self.store._event(connection,plan_id,"background_work_held",{"reason":reason})
                return False
            connection.execute("UPDATE orchestration_backlog SET state='dispatched',updated_at=? WHERE plan_id=?",(utc_now_iso(),plan_id))
            connection.execute("UPDATE orchestration_plans SET status='active',revision=revision+1,updated_at=? WHERE plan_id=?",(utc_now_iso(),plan_id))
            self.store._event(connection,plan_id,"background_work_dispatched",{"authorized_revision":current["authorized_revision"]})
            return True

    def cancel(self, plan_id):
        """Remove only queued work. Running plans use the ordinary cancel operation."""
        with self.store._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            changed=connection.execute("UPDATE orchestration_backlog SET state='canceled',updated_at=? WHERE plan_id=? AND state IN ('pending','held')",
                                       (utc_now_iso(),plan_id)).rowcount
            if changed:
                self.store._event(connection,plan_id,"background_work_canceled",{})
        return bool(changed)

    def dispatch_once(self):
        pending=self.list()
        if self.mode == "finish_only":
            return None
        # Blocked foreground work still belongs to the foreground objective.
        if self.store.active_plans() or self.foreground_busy():
            return None
        for item in pending:
            if item["state"] != "pending":
                continue
            plan_id=item["plan_id"]
            try:
                with _authorization_source(self.store.path.parent,item["authorization_session_id"],
                        item["authorization_event_sequence"],item["authorization_event_hash"]):
                    claimed=self._claim_pending(item)
            except BackgroundAuthorizationError:
                self._hold_pending(item,"original authorization source unverified")
                continue
            if claimed is None:
                return None
            if not claimed:
                continue
            # A crash after this commit is recovered by advance_active_plans.
            # Recovery independently rechecks original source and receipt.
            self.manager.advance(plan_id)
            return plan_id
        if self.mode != "autonomous_continue" or self.idea_generator is None:
            return None
        now = time.monotonic()
        if now < self._next_autonomous_idea_time:
            return None
        self._next_autonomous_idea_time = now + self.autonomous_idea_interval_seconds
        idea = self.idea_generator()
        if not isinstance(idea, dict) or not idea.get("create"):
            return None
        objective = str(idea.get("objective") or "").strip()
        worker_objective = str(idea.get("worker_objective") or "").strip()
        reason = str(idea.get("reason") or "").strip()
        if not objective or not worker_objective or not reason:
            raise ValueError("autonomous idea generator returned an incomplete plan candidate")
        plan = self.manager.create_plan(objective, reporting_mode="important")
        self.manager.add_worker(plan.plan_id, worker_objective)
        with self.store._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.store._event(connection, plan.plan_id, "autonomous_work_generated", {
                "reason": reason, "objective": objective, "worker_objective": worker_objective,
            })
        self.store.set_plan_status(plan.plan_id, "active", reason="autonomous keep-working mode")
        self.manager.advance(plan.plan_id)
        return plan.plan_id
