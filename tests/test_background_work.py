from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace

import pytest

from swaag.background_work import BackgroundWork
from swaag.history import HistoryStore
from swaag.orchestration import OrchestrationManager, OrchestrationStore
from swaag.orchestration_api import OrchestrationApi
from swaag.tools.background_work import BackgroundWorkTool
from swaag.types import Message
@dataclass
class _Worker:
    worker_id: str
    status: str = "created"
    result: str | None = None
    error: str | None = None
    inference_weight: float = 1.0


class _Store:
    def __init__(self):
        self.items: dict[str, _Worker] = {}

    def get(self, worker_id: str) -> _Worker:
        if worker_id not in self.items:
            raise FileNotFoundError(worker_id)
        return self.items[worker_id]

    def set_inference_weight(self, worker_id: str, weight: float) -> _Worker:
        current = self.get(worker_id)
        updated = replace(current, inference_weight=float(weight))
        self.items[worker_id] = updated
        return updated


class _Workers:
    def __init__(self):
        self.store = _Store()
        self.created: list[str] = []
        self.canceled: list[str] = []

    def create(
        self,
        objective: str,
        *,
        name: str | None = None,
        inference_weight: float = 1.0,
    ):
        worker = _Worker(
            f"worker-{len(self.store.items)+1}",
            inference_weight=float(inference_weight),
        )
        self.store.items[worker.worker_id] = worker
        self.created.append(objective)
        return worker

    def start(self, worker_id: str):
        current = self.store.get(worker_id)
        updated = replace(current, status="queued")
        self.store.items[worker_id] = updated
        return updated


    def message(self, worker_id: str, message: str, *, source: str, resume_if_idle: bool = True):
        current = self.store.get(worker_id)
        return current

    def cancel(self, worker_id: str, *, reason: str):
        current = self.store.get(worker_id)
        updated = replace(current, status="canceled")
        self.store.items[worker_id] = updated
        self.canceled.append(worker_id)
        return updated


def setup(tmp_path, *, mode="authorized_backlog", maximum=128):
    workers=_Workers()
    manager=OrchestrationManager(workers,store=OrchestrationStore(tmp_path))
    backlog=BackgroundWork(manager,mode=mode,max_pending=maximum,foreground_busy=lambda:False)
    history=HistoryStore(tmp_path)
    state=history.create(config_fingerprint="test",model_base_url="http://test")
    authorization=history.record_event(state,"message_added",{"message":asdict(Message(
        role="user",content="After the current task finishes, run the queued repository checks.",created_at="now"))})
    return workers,manager,backlog,state,authorization


def plan(manager):
    item=manager.create_plan("Run authorized repository checks")
    manager.add_worker(item.plan_id,"Inspect the repository")
    return item.plan_id


def enqueue(backlog,plan_id,state,event):
    return backlog.enqueue(plan_id,authorization_session_id=state.session_id,authorization_event_sequence=event.sequence)


def test_default_finish_only_keeps_authorized_work_durable_without_starting(tmp_path):
    workers,manager,backlog,state,event=setup(tmp_path,mode="finish_only")
    plan_id=plan(manager)
    enqueue(backlog,plan_id,state,event)
    assert backlog.dispatch_once() is None
    assert manager.start_ready(plan_id)==[]  # normal polling cannot bypass idle policy
    assert workers.created==[]
    restarted=BackgroundWork(manager,foreground_busy=lambda:False)
    assert restarted.list()[0]["authorization_event_hash"]==event.hash
    assert restarted.dispatch_once() is None


def test_foreground_activity_and_active_plans_defer_dispatch(tmp_path):
    workers,manager,backlog,state,event=setup(tmp_path)
    plan_id=plan(manager)
    enqueue(backlog,plan_id,state,event)
    backlog.foreground_busy=lambda:True
    assert backlog.dispatch_once() is None
    backlog.foreground_busy=lambda:False
    foreground=plan(manager)
    manager.start_ready(foreground)
    assert backlog.dispatch_once() is None
    assert len(workers.created)==1
    manager.cancel_plan(foreground,reason="foreground complete for fixture")
    assert backlog.dispatch_once()==plan_id
    assert len(workers.created)==2
    assert backlog.dispatch_once() is None


def test_exact_retry_cancel_and_capacity_do_not_lose_queued_work(tmp_path):
    workers,manager,backlog,state,event=setup(tmp_path,maximum=1)
    first,second=plan(manager),plan(manager)
    original=enqueue(backlog,first,state,event)
    assert enqueue(backlog,first,state,event)==original
    with pytest.raises(ValueError,match="capacity"):
        enqueue(backlog,second,state,event)
    assert [item["plan_id"] for item in backlog.list()]==[first]
    assert backlog.cancel(first)
    assert not backlog.cancel(first)
    enqueue(backlog,second,state,event)
    assert backlog.dispatch_once()==second
    assert len(workers.created)==1


def test_plan_mutation_requires_renewed_authorization(tmp_path):
    workers,manager,backlog,state,event=setup(tmp_path)
    plan_id=plan(manager)
    enqueue(backlog,plan_id,state,event)
    manager.add_worker(plan_id,"Changed scope")
    assert backlog.dispatch_once() is None
    assert backlog.list()[0]["state"]=="held"
    assert workers.created==[]
    assert manager.start_ready(plan_id)==[]
    enqueue(backlog,plan_id,state,event)
    assert backlog.dispatch_once()==plan_id
    assert len(workers.created)==2


def test_missing_or_nonuser_authorization_is_rejected(tmp_path):
    workers,manager,backlog,state,event=setup(tmp_path)
    plan_id=plan(manager)
    history=HistoryStore(tmp_path)
    assistant=history.record_event(state,"message_added",{"message":asdict(Message(
        role="assistant",content="I invented a task",created_at="now"))})
    for sequence in (999999,assistant.sequence,True):
        with pytest.raises(ValueError):
            backlog.enqueue(plan_id,authorization_session_id=state.session_id,authorization_event_sequence=sequence)
    assert backlog.list()==[]
    assert workers.created==[]


def test_dispatch_commit_is_recovered_after_process_failure_without_second_plan(tmp_path,monkeypatch):
    workers,manager,backlog,state,event=setup(tmp_path)
    plan_id=plan(manager)
    enqueue(backlog,plan_id,state,event)
    advance=manager.advance
    def crash(_): raise RuntimeError("simulated process exit after dispatch commit")
    monkeypatch.setattr(manager,"advance",crash)
    with pytest.raises(RuntimeError,match="process exit"):
        backlog.dispatch_once()
    assert manager.store.get_plan(plan_id).status=="active"
    assert backlog.list()==[]
    monkeypatch.setattr(manager,"advance",advance)
    restarted=OrchestrationManager(workers,store=OrchestrationStore(tmp_path))
    restarted.advance_active_plans()
    restarted.advance_active_plans()
    assert len(workers.created)==1
    assert len(restarted.store.list_plans())==1


def test_concurrent_dispatchers_claim_only_one_plan(tmp_path):
    workers,manager,backlog,state,event=setup(tmp_path)
    ids=[plan(manager),plan(manager)]
    for plan_id in ids: enqueue(backlog,plan_id,state,event)
    other=BackgroundWork(manager,mode="authorized_backlog",foreground_busy=lambda:False)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(lambda queue:queue.dispatch_once(),[backlog,other]))
    assert sum(item is not None for item in results)==1
    assert len(workers.created)==1
    assert len(backlog.list())==1


def test_api_and_tool_are_explicit_about_mode_and_side_effects(tmp_path):
    _,manager,backlog,state,event=setup(tmp_path)
    api=OrchestrationApi(manager,background_work=backlog)
    plan_id=plan(manager)
    result=api.execute("backlog.enqueue",{"plan_id":plan_id,"authorization_session_id":state.session_id,"authorization_event_sequence":event.sequence})
    assert result["item"]["state"]=="pending"
    assert api.execute("backlog.list")["mode"]=="authorized_backlog"
    assert api.execute("backlog.cancel",{"plan_id":plan_id})["canceled"]
    tool=BackgroundWorkTool()
    assert tool.effective_kind(tool.validate({"operation":"list","plan_id":None,"authorization_event_sequence":None}))=="pure"
    assert tool.effective_kind(tool.validate({"operation":"enqueue","plan_id":plan_id,"authorization_event_sequence":event.sequence}))=="side_effect"
    assert set(tool.input_schema["required"])==set(tool.input_schema["properties"])


def test_autonomous_mode_declines_and_throttles_idea_generation(tmp_path, monkeypatch):
    workers,manager,_,_,_=setup(tmp_path)
    calls=[]
    backlog=BackgroundWork(
        manager, mode="autonomous_continue", foreground_busy=lambda:False,
        idea_generator=lambda: calls.append("called") or {
            "create": False, "objective": "", "worker_objective": "", "reason": "No useful task."},
        autonomous_idea_interval_seconds=60,
    )
    times=iter([100.0, 101.0])
    monkeypatch.setattr("swaag.background_work.time.monotonic", lambda: next(times))
    assert backlog.dispatch_once() is None
    assert backlog.dispatch_once() is None
    assert calls == ["called"]
    assert workers.created == []


def test_autonomous_mode_generates_one_auditable_plan(tmp_path, monkeypatch):
    workers,manager,_,_,_=setup(tmp_path)
    backlog=BackgroundWork(
        manager, mode="autonomous_continue", foreground_busy=lambda:False,
        idea_generator=lambda: {
            "create": True,
            "objective": "Improve repository verification",
            "worker_objective": "Inspect verification failures and propose one evidence-backed improvement",
            "reason": "Durable user history repeatedly prioritizes verification quality.",
        },
        autonomous_idea_interval_seconds=60,
    )
    monkeypatch.setattr("swaag.background_work.time.monotonic", lambda: 100.0)
    plan_id=backlog.dispatch_once()
    assert plan_id is not None
    snapshot=manager.store.snapshot(plan_id)
    assert snapshot["plan"].status == "active"
    assert workers.created == ["Inspect verification failures and propose one evidence-backed improvement"]
    generated=[event for event in snapshot["events"] if event["event_type"] == "autonomous_work_generated"]
    assert len(generated) == 1
    assert generated[0]["payload"]["reason"] == "Durable user history repeatedly prioritizes verification quality."
    assert backlog.dispatch_once() is None
    assert len(manager.store.list_plans()) == 1


def test_authorized_backlog_precedes_autonomous_idea_generation(tmp_path):
    workers,manager,_,state,event=setup(tmp_path)
    calls=[]
    backlog=BackgroundWork(
        manager, mode="autonomous_continue", foreground_busy=lambda:False,
        idea_generator=lambda: calls.append("called") or {
            "create": True, "objective": "invented", "worker_objective": "invented", "reason": "invented"},
    )
    plan_id=plan(manager)
    enqueue(backlog,plan_id,state,event)
    assert backlog.dispatch_once() == plan_id
    assert calls == []
    assert workers.created == ["Inspect the repository"]


def test_non_autonomous_modes_never_call_idea_generator(tmp_path):
    for mode in ("finish_only", "authorized_backlog"):
        workers,manager,_,_,_=setup(tmp_path)
        calls=[]
        backlog=BackgroundWork(
            manager, mode=mode, foreground_busy=lambda:False,
            idea_generator=lambda: calls.append("called") or {"create": False},
        )
        assert backlog.dispatch_once() is None
        assert calls == []
        assert workers.created == []


def _replace_authorization(tmp_path, state, event):
    """Replace only the disposable fixture's fully verified source and index."""
    from swaag.events import compute_event_hash
    from swaag.utils import stable_json_dumps
    history=HistoryStore(tmp_path)
    rows=history.read_history(state.session_id)
    # The returned append object can acquire message provenance metadata
    # when projected into runtime state. Read the actual canonical bytes,
    # and compare the durable identity rather than that mutable projection.
    original=rows[-1]
    assert (original.id,original.hash,original.sequence)==(event.id,event.hash,event.sequence)
    changed=replace(original, payload={"message":{**original.payload["message"],
        "content":"Synthetic replacement, not the original authority."}}, hash="")
    changed.hash=compute_event_hash(changed)
    assert changed.hash!=original.hash
    rows[-1]=changed
    history.history_path(state.session_id).write_text(
        "".join(stable_json_dumps(asdict(row))+"\n" for row in rows))
    with history._sqlite_connect() as db:
        db.execute("DELETE FROM events_fts WHERE session_id=?",(state.session_id,))
        db.execute("DELETE FROM events WHERE session_id=?",(state.session_id,))
        for row in rows:
            history._sqlite_insert_event(db,row)
    assert history.read_history(state.session_id)[-1]==changed
    return changed


def _backlog_row(manager, plan_id):
    with manager.store._connect() as db:
        row=db.execute("SELECT * FROM orchestration_backlog WHERE plan_id=?",(plan_id,)).fetchone()
        return dict(row) if row is not None else None


@pytest.mark.parametrize("damage", ["missing_source","corrupt_source","valid_replacement",
    "wrong_row_hash","missing_enqueue_event","changed_enqueue_event"])
def test_dispatch_refuses_lost_original_authorization(tmp_path,damage):
    workers,manager,backlog,state,event=setup(tmp_path)
    plan_id=plan(manager)
    original=enqueue(backlog,plan_id,state,event)
    history=HistoryStore(tmp_path)
    path=history.history_path(state.session_id)
    if damage=="missing_source":
        path.unlink()
    elif damage=="corrupt_source":
        with path.open("ab") as out:out.write(b"not a canonical event\n")
    elif damage=="valid_replacement":
        _replace_authorization(tmp_path,state,event)
    else:
        with manager.store._connect() as db:
            if damage=="wrong_row_hash":
                db.execute("UPDATE orchestration_backlog SET authorization_event_hash=? WHERE plan_id=?",("0"*64,plan_id))
            elif damage=="missing_enqueue_event":
                db.execute("DELETE FROM orchestration_events WHERE plan_id=? AND event_type='background_work_enqueued'",(plan_id,))
            else:
                db.execute("UPDATE orchestration_events SET payload_json='{}' WHERE plan_id=? AND event_type='background_work_enqueued'",(plan_id,))
    before=path.read_bytes() if path.exists() else None
    assert backlog.dispatch_once() is None
    row=_backlog_row(manager,plan_id)
    assert row["state"]=="held"
    assert row["authorization_event_sequence"]==original["authorization_event_sequence"]
    assert row["authorized_revision"]==original["authorized_revision"]
    assert manager.store.get_plan(plan_id).status=="draft"
    assert workers.created==[] and manager.start_ready(plan_id)==[]
    snapshot=manager.store.snapshot(plan_id)
    assert [e["event_type"] for e in snapshot["events"]].count("background_work_held")==1
    assert not any(e["event_type"]=="background_work_dispatched" for e in snapshot["events"])
    assert backlog.dispatch_once() is None
    assert manager.store.snapshot(plan_id)==snapshot
    assert (path.read_bytes() if path.exists() else None)==before


@pytest.mark.parametrize("damage", ["missing_source","missing_dispatch_event","missing_enqueue_event"])
def test_crash_recovery_does_not_start_with_unverified_original(tmp_path,monkeypatch,damage):
    workers,manager,backlog,state,event=setup(tmp_path)
    plan_id=plan(manager)
    enqueue(backlog,plan_id,state,event)
    def crash(_):raise RuntimeError("after claim")
    monkeypatch.setattr(manager,"advance",crash)
    with pytest.raises(RuntimeError,match="after claim"):
        backlog.dispatch_once()
    original=_backlog_row(manager,plan_id)
    assert original["state"]=="dispatched"
    if damage=="missing_source":
        HistoryStore(tmp_path).history_path(state.session_id).unlink()
    else:
        kind="background_work_dispatched" if damage=="missing_dispatch_event" else "background_work_enqueued"
        with manager.store._connect() as db:
            db.execute("DELETE FROM orchestration_events WHERE plan_id=? AND event_type=?",(plan_id,kind))
    restarted=OrchestrationManager(workers,store=OrchestrationStore(tmp_path))
    restarted.advance_active_plans()
    restarted.advance_active_plans()
    row=_backlog_row(restarted,plan_id)
    assert row["state"]=="dispatch_blocked" and workers.created==[]
    assert all(row[k]==original[k] for k in ("authorized_revision","authorization_session_id",
        "authorization_event_sequence","authorization_event_hash","created_at"))
    snap=restarted.store.snapshot(plan_id)
    assert sum(e["event_type"]=="background_work_dispatch_blocked" for e in snap["events"])==1
    assert all(n["worker_id"] is None for n in snap["nodes"])
    assert not BackgroundWork(restarted).cancel(plan_id)
    assert restarted.start_ready(plan_id)==[]


def test_recovery_with_missing_backlog_row_never_treats_plan_as_ordinary(tmp_path,monkeypatch):
    workers,manager,backlog,state,event=setup(tmp_path)
    plan_id=plan(manager)
    enqueue(backlog,plan_id,state,event)
    def crash(_):raise RuntimeError("after claim")
    monkeypatch.setattr(manager,"advance",crash)
    with pytest.raises(RuntimeError,match="after claim"):
        backlog.dispatch_once()
    with manager.store._connect() as db:
        db.execute("DELETE FROM orchestration_backlog WHERE plan_id=?",(plan_id,))
    restarted=OrchestrationManager(workers,store=OrchestrationStore(tmp_path))
    assert restarted.start_ready(plan_id)==[]
    assert workers.created==[] and _backlog_row(restarted,plan_id) is None


def test_exact_pending_retry_requires_original_hash(tmp_path):
    workers,manager,backlog,state,event=setup(tmp_path)
    plan_id=plan(manager)
    original=enqueue(backlog,plan_id,state,event)
    changed=_replace_authorization(tmp_path,state,event)
    with pytest.raises(ValueError,match="cancel the queued"):
        enqueue(backlog,plan_id,state,changed)
    assert _backlog_row(manager,plan_id)==original and workers.created==[]


def test_original_authority_is_rechecked_before_start_after_worker_creation(tmp_path,monkeypatch):
    workers,manager,backlog,state,event=setup(tmp_path)
    plan_id=plan(manager)
    enqueue(backlog,plan_id,state,event)
    create=workers.create
    def create_then_lose_source(*args,**kwargs):
        worker=create(*args,**kwargs)
        HistoryStore(tmp_path).history_path(state.session_id).unlink()
        return worker
    monkeypatch.setattr(workers,"create",create_then_lose_source)
    backlog.dispatch_once()
    assert len(workers.created)==1
    assert list(workers.store.items.values())[0].status=="created"
    assert _backlog_row(manager,plan_id)["state"]=="dispatch_blocked"
    assert manager.start_ready(plan_id)==[]
    assert list(workers.store.items.values())[0].status=="created"


def test_lost_authority_does_not_release_successor_or_cancel_existing_worker(tmp_path):
    workers,manager,backlog,state,event=setup(tmp_path)
    p=manager.create_plan("Two sequential checks",scheduling_mode="sequential")
    first=manager.add_worker(p.plan_id,"First check")
    second=manager.add_worker(p.plan_id,"Second check")
    manager.add_dependency(p.plan_id,first,second)
    enqueue(backlog,p.plan_id,state,event)
    assert backlog.dispatch_once()==p.plan_id
    worker_id=next(iter(workers.store.items))
    assert workers.store.items[worker_id].status=="queued"
    HistoryStore(tmp_path).history_path(state.session_id).unlink()
    workers.store.items[worker_id]=replace(workers.store.items[worker_id],status="completed",result="first result")
    manager.advance(p.plan_id)
    assert workers.created==["First check"] and workers.canceled==[]
    assert _backlog_row(manager,p.plan_id)["state"]=="dispatch_blocked"
    snap=manager.store.snapshot(p.plan_id)
    assert next(n for n in snap["nodes"] if n["node_id"]==first)["state"]=="completed"
    assert next(n for n in snap["nodes"] if n["node_id"]==second)["worker_id"] is None


def test_original_authority_survives_verified_archive_and_append(tmp_path):
    workers,manager,backlog,state,event=setup(tmp_path)
    plan_id=plan(manager)
    original=enqueue(backlog,plan_id,state,event)
    history=HistoryStore(tmp_path)
    history.record_event(state,"error",{"operation":"fixture","error_type":"Fixture","error":"unrelated append"})
    history.archive_session(state.session_id,remove_active=True)
    assert history.read_history(state.session_id)[event.sequence-1].hash==event.hash
    assert backlog.dispatch_once()==plan_id
    assert workers.created==["Inspect the repository"]
    row=_backlog_row(manager,plan_id)
    assert row["state"]=="dispatched" and row["authorization_event_hash"]==original["authorization_event_hash"]


def test_verified_canceled_queue_can_be_explicitly_started_but_forged_cancel_cannot(tmp_path):
    workers,manager,backlog,state,event=setup(tmp_path)
    valid,bad=plan(manager),plan(manager)
    enqueue(backlog,valid,state,event)
    enqueue(backlog,bad,state,event)
    with manager.store._connect() as db:
        db.execute("UPDATE orchestration_backlog SET state='canceled' WHERE plan_id=?",(bad,))
    assert manager.start_ready(bad)==[]
    assert backlog.cancel(valid)
    assert len(manager.start_ready(valid))==1
    assert workers.created==["Inspect the repository"]


def test_spent_background_dispatch_cannot_be_requeued_with_missing_row(tmp_path,monkeypatch):
    workers,manager,backlog,state,event=setup(tmp_path)
    plan_id=plan(manager)
    enqueue(backlog,plan_id,state,event)
    def crash(_):raise RuntimeError("after claim")
    monkeypatch.setattr(manager,"advance",crash)
    with pytest.raises(RuntimeError,match="after claim"):
        backlog.dispatch_once()
    with manager.store._connect() as db:
        db.execute("DELETE FROM orchestration_backlog WHERE plan_id=?",(plan_id,))
        db.execute("UPDATE orchestration_plans SET status='draft' WHERE plan_id=?",(plan_id,))
    with pytest.raises(ValueError,match="prior background dispatch"):
        enqueue(backlog,plan_id,state,event)
    assert workers.created==[] and _backlog_row(manager,plan_id) is None
