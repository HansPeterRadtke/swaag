"""Actual controller/history replacement regression; deterministic local model only."""
from pathlib import Path

from swaag.orchestration import OrchestrationManager
from swaag.orchestration_api import OrchestrationApi
from swaag.runtime import AgentRuntime
from swaag.workers import WorkerManager
from tests.test_agent_action_loop import FakeModelClient, _action


def test_failed_node_replacement_preserves_old_sessions_and_runs_only_remainder(make_config, tmp_path):
    permitted = tmp_path / "permitted"
    permitted.mkdir()
    target = permitted / "remaining.txt"
    target.write_text("remaining fixture", encoding="utf-8")
    denied = tmp_path / "excluded" / "old.txt"
    config = make_config(model__context_limit=32000)
    config.tools.read_roots = [permitted]
    config.tools.enabled = ["read_file", "calculator"]
    client = FakeModelClient([
        _action(message="predecessor evidence"),
        _action(tool_calls=[("read_file", {"path": str(denied)})], continue_loop=True),
        _action(tool_calls=[("read_file", {"path": str(target)})], continue_loop=True),
        _action(message="remainder complete"),
    ])
    runtime = AgentRuntime(config, model_client=client)
    workers = WorkerManager(runtime, max_workers=1)
    manager = OrchestrationManager(workers)
    api = OrchestrationApi(manager)
    try:
        pid = api.execute("create", {"objective": "fixture graph", "scheduling_mode": "sequential"})["plan"]["plan_id"]
        first = api.execute("node.add", {"plan_id": pid, "objective": "Return predecessor evidence"})["node_id"]
        second = api.execute("node.add", {"plan_id": pid, "objective": f"Inspect the exact file {denied}."})["node_id"]
        api.execute("dependency.add", {"plan_id": pid, "source_node_id": first, "target_node_id": second})
        a, = api.execute("start", {"plan_id": pid})["started_worker_ids"]
        first_result = workers.wait(a, timeout_seconds=15)
        assert first_result.status == "completed" and first_result.result == "predecessor evidence"
        api.execute("advance", {"plan_id": pid})
        b, = [w.worker_id for w in workers.store.list() if w.worker_id != a]
        failed = workers.wait(b, timeout_seconds=15)
        assert failed.status == "failed"
        api.execute("advance", {"plan_id": pid})
        old = {}
        for worker in (first_result, failed):
            path = runtime.history.history_path(worker.session_id)
            old[worker.worker_id] = (worker, path.read_bytes(), runtime.history.rebuild_from_history(worker.session_id, write_projections=False).session_name)
        assert len(client.requests) == 2
        api.execute("node.revise", {"plan_id": pid, "node_id": second, "objective": f"Read only {target} and report remainder complete.", "replace_worker": True})
        revised = api.execute("get", {"plan_id": pid})
        assert next(n for n in revised["nodes"] if n["node_id"] == second)["worker_id"] is None
        new, = api.execute("start", {"plan_id": pid})["started_worker_ids"]
        assert new not in old
        result = workers.wait(new, timeout_seconds=15)
        assert result.status == "completed" and result.result == "remainder complete"
        final = api.execute("advance", {"plan_id": pid})
        assert final["plan"]["status"] == "completed"
        assert {n["worker_id"] for n in final["nodes"]} == {a, new}
        assert result.objective.endswith(first_result.result)
        assert str(denied) not in result.objective
        assert len(client.requests) == 4 and not client.responses
        for wid, (record, journal, name) in old.items():
            assert workers.store.get(wid) == record
            assert runtime.history.history_path(record.session_id).read_bytes() == journal
            assert runtime.history.rebuild_from_history(record.session_id, write_projections=False).session_name == name
        entries = runtime.history.list_session_entries()
        assert len(entries) == 3 and len({e["session_name"] for e in entries}) == 3
        name = runtime.history.rebuild_from_history(result.session_id, write_projections=False).session_name
        assert name.startswith(f"plan:{pid}:{second}:attempt_")
        events = runtime.history.read_history(result.session_id)
        calls = [e.payload for e in events if e.event_type == "tool_called"]
        assert [(x["tool_name"], x["tool_input"]["path"]) for x in calls] == [("read_file", str(target))]
        assert len([e for e in events if e.event_type == "tool_result"]) == 1
        assert len([e for e in events if e.event_type == "tool_error"]) == 0
        assert api.execute("start", {"plan_id": pid})["started_worker_ids"] == []
        assert len(client.requests) == 4
    finally:
        workers.shutdown(wait=True)


def test_existing_legacy_plan_session_name_is_not_reused(make_config):
    config = make_config(model__context_limit=32000)
    client = FakeModelClient([_action(message="fresh result")])
    runtime = AgentRuntime(config, model_client=client)
    workers = WorkerManager(runtime, max_workers=1)
    manager = OrchestrationManager(workers)
    api = OrchestrationApi(manager)
    try:
        pid = api.execute("create", {"objective": "new attempt"})["plan"]["plan_id"]
        node = api.execute("node.add", {"plan_id": pid, "objective": "new worker"})["node_id"]
        legacy = runtime.create_or_load_session()
        runtime.history.rename_session(legacy.session_id, f"plan:{pid}:{node}")
        source = runtime.history.history_path(legacy.session_id)
        before = source.read_bytes()
        wid, = api.execute("start", {"plan_id": pid})["started_worker_ids"]
        result = workers.wait(wid, timeout_seconds=15)
        assert result.status == "completed" and result.session_id != legacy.session_id
        assert api.execute("advance", {"plan_id": pid})["plan"]["status"] == "completed"
        assert source.read_bytes() == before
        entries = runtime.history.list_session_entries()
        assert len(entries) == 2 and len({e["session_name"] for e in entries}) == 2
        assert len(client.requests) == 1
    finally:
        workers.shutdown(wait=True)
