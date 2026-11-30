from __future__ import annotations

import json
import threading
import time
from typing import Any

import pytest

from swaag.model import CompletionRequestPolicy
from swaag.preemption import ModelCallPreempted
from swaag.runtime import AgentRuntime
from swaag.structured_output import merge_caller_output, prepare_caller_output_spec
from swaag.task_api import TaskApi
from swaag.types import CompletionResult, ContractSpec
from swaag.workers import WorkerManager


def _closed(properties: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _worker_action(message: str) -> str:
    return json.dumps(
        {
            "assistant_message": message,
            "tool_calls": [],
            "continue_loop": False,
            "silent_completion": False,
            "questions": [],
            "status": {
                "situation": "The current result is ready.",
                "action": "Return the current result.",
                "reason": "The available evidence supports the response.",
                "importance": "normal",
            },
        }
    )


class _StructuredOutputClient:
    is_deterministic_test_client = True

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def tokenize(self, text: str) -> int:
        return len(text.split()) if text.strip() else 0

    def tokenize_selection(self, text: str) -> int:
        return self.tokenize(text)

    def select_request_policy(self, *, contract: ContractSpec, **_kwargs):
        return CompletionRequestPolicy(
            "test", "server_schema", contract.mode, 10, 0.01
        )

    def resolve_contract(self, contract: ContractSpec, **kwargs):
        return contract, self.select_request_policy(contract=contract, **kwargs)

    def build_completion_request(
        self,
        prompt: str,
        *,
        max_tokens: int,
        contract: ContractSpec,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        return {
            "prompt": prompt,
            "n_predict": max_tokens,
            "contract": contract.name,
            "json_schema": contract.json_schema,
        }

    def send_completion(self, payload: dict[str, Any], **_kwargs) -> CompletionResult:
        self.requests.append(payload)
        if payload["contract"] == "agent_action":
            text = json.dumps(
                {
                    "assistant_message": "The audit found no remaining defects.",
                    "tool_calls": [],
                    "continue_loop": False,
                    "silent_completion": False,
                    "questions": [],
                    "status": {
                        "situation": "The audit is complete.",
                        "action": "Report the verified result.",
                        "reason": "The available evidence supports completion.",
                        "importance": "normal",
                    },
                }
            )
        else:
            assert payload["contract"] == "caller_structured_output"
            text = json.dumps({"finding": "no remaining defects", "confidence": "high"})
        return CompletionResult(
            text=text,
            raw_request=payload,
            raw_response={"content": text},
            prompt_tokens=None,
            completion_tokens=None,
            finish_reason="stop",
        )


class _CancellableStructuredOutputClient(_StructuredOutputClient):
    def __init__(self) -> None:
        super().__init__()
        self.structured_started = threading.Event()

    def send_completion(self, payload: dict[str, Any], *, cancel_check=None, **kwargs):
        if payload["contract"] == "agent_action":
            return super().send_completion(payload, **kwargs)
        self.requests.append(payload)
        self.structured_started.set()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if cancel_check is not None and cancel_check():
                raise ModelCallPreempted("structured output cancellation observed")
            time.sleep(0.005)
        raise AssertionError("structured output cancellation was not observed")


class _RedirectableStructuredOutputClient(_StructuredOutputClient):
    def __init__(self) -> None:
        super().__init__()
        self.action_calls = 0
        self.structured_calls = 0
        self.structured_started = threading.Event()

    def send_completion(self, payload: dict[str, Any], *, cancel_check=None, **kwargs):
        self.requests.append(payload)
        if payload["contract"] == "agent_action":
            self.action_calls += 1
            if self.action_calls == 1:
                text = _worker_action("stale candidate")
            else:
                assert "new exact direction" in str(payload["prompt"])
                text = _worker_action("revised complete")
            return CompletionResult(
                text=text,
                raw_request=payload,
                raw_response={"content": text},
                prompt_tokens=None,
                completion_tokens=None,
                finish_reason="stop",
            )
        assert payload["contract"] == "caller_structured_output"
        self.structured_calls += 1
        if self.structured_calls == 1:
            self.structured_started.set()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if cancel_check is not None and cancel_check():
                    raise ModelCallPreempted("structured output redirect observed")
                time.sleep(0.005)
            raise AssertionError("structured output redirect was not observed")
        text = json.dumps({"finding": "revised complete"})
        return CompletionResult(
            text=text,
            raw_request=payload,
            raw_response={"content": text},
            prompt_tokens=None,
            completion_tokens=None,
            finish_reason="stop",
        )


class _OutputLimitedStructuredOutputClient(_StructuredOutputClient):
    def __init__(self) -> None:
        super().__init__()
        self.limited = False

    def send_completion(self, payload: dict[str, Any], **kwargs) -> CompletionResult:
        if payload["contract"] == "caller_structured_output" and not self.limited:
            self.limited = True
            self.requests.append(payload)
            return CompletionResult(
                text="{",
                raw_request=payload,
                raw_response={"content": "{", "stop_type": "limit"},
                prompt_tokens=None,
                completion_tokens=payload["n_predict"],
                finish_reason="length",
            )
        return super().send_completion(payload, **kwargs)


def test_caller_structured_output_recompiles_after_output_starvation(
    make_config,
) -> None:
    client = _OutputLimitedStructuredOutputClient()
    runtime = AgentRuntime(
        make_config(model__context_limit=12_000, model__max_retries=1),
        model_client=client,
    )
    state = runtime.create_or_load_session()
    output = runtime.generate_caller_structured_output(
        state,
        original_request="Return the audit finding.",
        assistant_message="The audit found no remaining defects.",
        tool_results=[],
        semantic_schema=_closed(
            {
                "finding": {"type": "string"},
                "confidence": {"type": "string", "enum": ["low", "high"]},
            }
        ),
    )

    assert output == {"finding": "no remaining defects", "confidence": "high"}
    assert len(client.requests) == 2
    assert client.requests[1]["n_predict"] > client.requests[0]["n_predict"]


def test_output_spec_separates_semantic_and_mechanical_fields() -> None:
    schema = _closed(
        {
            "finding": {"type": "string"},
            "worker": {"type": "string"},
            "attempts": {"type": "integer"},
        }
    )
    spec = prepare_caller_output_spec(
        schema,
        {"worker": "worker_id", "attempts": "run_count"},
    )

    assert spec is not None
    assert list(spec.semantic_schema["properties"]) == ["finding"]
    assert merge_caller_output(
        spec,
        {"finding": "verified"},
        {"worker_id": "worker_1", "run_count": 2},
    ) == {"finding": "verified", "worker": "worker_1", "attempts": 2}


def test_output_spec_rejects_unknown_mechanical_sources() -> None:
    with pytest.raises(ValueError, match="unsupported mechanical"):
        prepare_caller_output_spec(
            _closed({"value": {"type": "string"}}),
            {"value": "model_guess"},
        )


def test_task_api_generates_semantic_fields_and_fills_mechanics(
    make_config,
) -> None:
    client = _StructuredOutputClient()
    runtime = AgentRuntime(
        make_config(model__context_limit=32_000), model_client=client
    )
    manager = WorkerManager(runtime)
    api = TaskApi(manager)
    schema = _closed(
        {
            "finding": {"type": "string"},
            "confidence": {"type": "string", "enum": ["low", "high"]},
            "worker": {"type": "string"},
            "state": {"type": "string", "enum": ["completed"]},
            "attempts": {"type": "integer"},
        }
    )
    created = api.execute(
        "create",
        {
            "objective": "Audit the implementation and report the verified finding.",
            "output_schema": schema,
            "mechanical_fields": {
                "worker": "worker_id",
                "state": "status",
                "attempts": "run_count",
            },
            "start": True,
        },
    )
    worker_id = created["worker"]["worker_id"]

    finished = manager.wait(worker_id, timeout_seconds=10)
    inspected = api.execute("get", {"worker_id": worker_id})
    events = manager.events(worker_id)
    state = runtime.history.rebuild_from_history(
        finished.session_id, write_projections=False
    )
    manager.shutdown()

    output = inspected["structured_output"]
    assert output == {
        "finding": "no remaining defects",
        "confidence": "high",
        "worker": worker_id,
        "state": "completed",
        "attempts": 1,
    }
    caller_request = next(
        request
        for request in client.requests
        if request["contract"] == "caller_structured_output"
    )
    assert set(caller_request["json_schema"]["properties"]) == {
        "finding",
        "confidence",
    }
    assert "The audit found no remaining defects." in caller_request["prompt"]
    assert events[-1].payload["structured_output"] == output
    assert any(
        event.event_type == "caller_structured_output_created"
        for event in runtime.history.read_history(state.session_id)
    )


def test_caller_output_generation_is_cancellable_worker_inference(make_config) -> None:
    client = _CancellableStructuredOutputClient()
    runtime = AgentRuntime(
        make_config(model__context_limit=32_000), model_client=client
    )
    manager = WorkerManager(runtime)
    worker = manager.create(
        "Return a finding, then wait while its structured form is generated.",
        output_schema=_closed({"finding": {"type": "string"}}),
    )
    manager.start(worker.worker_id)
    assert client.structured_started.wait(timeout=10)

    requested = manager.cancel(worker.worker_id, reason="stop structured output")
    finished = manager.wait(worker.worker_id, timeout_seconds=10)
    manager.shutdown()

    assert requested.status == "cancellation_requested"
    assert finished.status == "canceled"
    assert runtime.history.read_active_run(worker.session_id) is None


def test_worker_message_rebuilds_preempted_caller_structured_output(make_config) -> None:
    client = _RedirectableStructuredOutputClient()
    runtime = AgentRuntime(
        make_config(model__context_limit=32_000), model_client=client
    )
    manager = WorkerManager(runtime)
    worker = manager.create(
        "Return the current finding.",
        output_schema=_closed({"finding": {"type": "string"}}),
    )
    manager.start(worker.worker_id)
    assert client.structured_started.wait(timeout=10)

    manager.message(worker.worker_id, "new exact direction")
    finished = manager.wait(worker.worker_id, timeout_seconds=10)
    structured_output = manager.structured_output(worker.worker_id)
    events = manager.events(worker.worker_id)
    manager.shutdown()

    assert finished.status == "completed"
    assert finished.result == "revised complete"
    assert finished.run_count == 2
    assert client.action_calls == 2
    assert client.structured_calls == 2
    assert structured_output == {"finding": "revised complete"}
    continuation = next(
        event
        for event in events
        if event.event_type == "worker_control_continuation_started"
    )
    assert continuation.payload["phase"] == "caller_structured_output"


class _TypedTerminalClient(_StructuredOutputClient):
    """Local deterministic controller fixture, not live inference evidence."""
    def __init__(self, replies, *, path=None):
        super().__init__()
        self.replies = list(replies)
        self.path = path
        self.selected_tool = False
        self.terminal_calls = 0

    def send_completion(self, payload, **kwargs):
        self.requests.append(payload)
        if payload['contract'] == 'agent_tool_call':
            calls = []
            if self.path is not None and not self.selected_tool:
                self.selected_tool = True
                calls = [{'tool_name':'python_source_structure','arguments':{'path':str(self.path)}}]
            text = json.dumps({'tool_calls':calls})
        else:
            assert payload['contract'] == 'caller_terminal_result_v1'
            self.terminal_calls += 1
            assert self.replies, 'Unexpected terminal retry'
            value = self.replies.pop(0)
            text = value if isinstance(value,str) else json.dumps(value)
        return CompletionResult(text=text,raw_request=payload,raw_response={'content':text},
                                prompt_tokens=None,completion_tokens=None,finish_reason='stop')


def _typed_config(make_config, **kwargs):
    return make_config(model__max_semantic_responsibilities_per_call=1,
                       model__context_limit=32000, model__max_retries=0,
                       tools__enabled=['python_source_structure'],
                       runtime__max_turn_actions=3, runtime__max_validation_recovery_cycles=1,
                       **kwargs)


def _typed_schema():
    return _closed({'count':{'type':'integer'}, 'first_test':{'type':'string'}})


def test_typed_terminal_explicit_schema_returns_actual_model_fields_without_second_output_call(make_config,tmp_path):
    source=tmp_path/'source.py'; source.write_text('def test_exact_fact():\n    pass\n')
    expected={'count':1,'first_test':'test_exact_fact'}
    client=_TypedTerminalClient([{'decision':{'complete':True,'result':expected}}],path=source)
    runtime=AgentRuntime(_typed_config(make_config),model_client=client)
    mgr=WorkerManager(runtime,max_workers=1)
    api=TaskApi(mgr)
    schema=_closed({**_typed_schema()['properties'],'worker':{'type':'string'}})
    try:
        item=api.execute('create',{'objective':'Inspect the authorized source and return the exact test facts.',
            'output_schema':schema,'mechanical_fields':{'worker':'worker_id'},'terminal_output':True,'start':True})
        wid=item['worker']['worker_id']; record=mgr.wait(wid,timeout_seconds=20)
        assert record.status=='completed',record.error
        assert json.loads(record.result)==expected
        assert mgr.structured_output(wid)=={**expected,'worker':wid}
        assert [x['contract'] for x in client.requests]==['agent_tool_call','agent_tool_call','caller_terminal_result_v1']
        assert 'test_exact_fact' in client.requests[-1]['prompt']  # Real tool result, not expected answer in objective.
        assert 'not as an escaped JSON string' in client.requests[-1]['prompt']
        assert all('Explicit caller-required terminal result fields' in x['prompt'] for x in client.requests[:2])
        result_schema=client.requests[-1]['json_schema']['properties']['decision']['anyOf'][0]['properties']['result']
        assert result_schema==_typed_schema()
        rows=runtime.history.read_history(record.session_id)
        assert sum(e.event_type=='tool_called' for e in rows)==sum(e.event_type=='tool_result' for e in rows)==1
        finish=next(e for e in rows if e.event_type=='turn_finished')
        assert finish.payload['caller_terminal_output']==expected
        assert finish.payload['budget_reports']==[e.payload['budget_report'] for e in rows if e.event_type=='model_request_sent']
        assert not any(e.event_type=='caller_structured_output_created' for e in rows)
        assert mgr.events(wid)[0].payload['caller_output_spec']['terminal_output'] is True
    finally:mgr.shutdown(wait=True)
    fresh=WorkerManager(runtime,max_workers=1)
    try:
        assert fresh.inspect(wid)['caller_output_spec']['terminal_output'] is True
        assert fresh.structured_output(wid)=={**expected,'worker':wid}
    finally:fresh.shutdown(wait=True)


def test_typed_terminal_incomplete_branch_is_failed_without_semantic_output(make_config):
    client=_TypedTerminalClient([{'decision':{'complete':False,'reason':'Required source is unavailable.'}}])
    runtime=AgentRuntime(_typed_config(make_config),model_client=client)
    mgr=WorkerManager(runtime,max_workers=1)
    try:
        w=mgr.create('Inspect an unavailable source.',output_schema=_typed_schema(),terminal_output=True)
        mgr.start(w.worker_id); r=mgr.wait(w.worker_id,timeout_seconds=20)
        assert r.status=='failed' and 'caller_terminal_incomplete' in r.error
        assert r.result=='Required source is unavailable.' and mgr.structured_output(w.worker_id) is None
        assert [x['contract'] for x in client.requests]==['agent_tool_call','caller_terminal_result_v1']
        rows=runtime.history.read_history(w.session_id);f=next(x for x in rows if x.event_type=='turn_finished')
        assert f.payload['status']=='failed' and 'caller_terminal_output' not in f.payload
        assert not any(x.event_type=='worker_completed' for x in mgr.events(w.worker_id))
        rebuilt=runtime.history.rebuild_from_history(w.session_id,write_projections=False)
        assert rebuilt.metrics.failed_turns==1 and rebuilt.metrics.successful_turns==0
    finally:mgr.shutdown(wait=True)


@pytest.mark.parametrize('bad',[
    {'decision':{'complete':True,'result':{'count':True,'first_test':'x'}}},
    {'decision':{'complete':True,'result':{'count':1,'first_test':'x'},'reason':'also incomplete'}},
    {'decision':{'complete':False,'reason':'  '}},
    '{"decision":{"complete":true,"result":{"count":1,"count":2,"first_test":"x"}}}',
    '{"decision":{"complete":true,"result":{"count":NaN,"first_test":"x"}}}',
])
def test_typed_terminal_invalid_candidate_rejected_then_real_valid_result(make_config,bad):
    expected={'count':1,'first_test':'x'}
    client=_TypedTerminalClient([bad,{'decision':{'complete':True,'result':expected}}])
    runtime=AgentRuntime(_typed_config(make_config),model_client=client)
    mgr=WorkerManager(runtime,max_workers=1)
    try:
        w=mgr.create('Return the typed result.',output_schema=_typed_schema(),terminal_output=True)
        mgr.start(w.worker_id);r=mgr.wait(w.worker_id,timeout_seconds=20)
        assert r.status=='completed',r.error
        assert client.terminal_calls==2 and mgr.structured_output(w.worker_id)==expected
        rows=runtime.history.read_history(w.session_id)
        assert sum(e.event_type=='agent_action_rejected' for e in rows)==1
        assert sum(e.event_type=='turn_finished' for e in rows)==1
        assert not any(e.event_type=='tool_called' for e in rows)
    finally:mgr.shutdown(wait=True)


def test_typed_terminal_caller_authority_is_explicit_and_legacy_payload_unchanged(make_config):
    assert 'terminal_output' not in prepare_caller_output_spec(_typed_schema()).payload()
    for kw in ({'terminal_output':True},{'output_schema':_typed_schema(),'terminal_output':'true'}):
        runtime=AgentRuntime(_typed_config(make_config),model_client=_TypedTerminalClient([]))
        mgr=WorkerManager(runtime,max_workers=1)
        try:
            with pytest.raises(ValueError,match='terminal_output'):mgr.create('A task.',**kw)
        finally:mgr.shutdown(wait=True)
    runtime=AgentRuntime(make_config(model__max_semantic_responsibilities_per_call=6),model_client=_TypedTerminalClient([]))
    mgr=WorkerManager(runtime,max_workers=1)
    try:
        with pytest.raises(ValueError,match='split-responsibility'):mgr.create('A task.',output_schema=_typed_schema(),terminal_output=True)
    finally:mgr.shutdown(wait=True)


def test_typed_terminal_resume_requires_same_explicit_split_mode(make_config):
    cfg=_typed_config(make_config);client=_TypedTerminalClient([]);runtime=AgentRuntime(cfg,model_client=client)
    mgr=WorkerManager(runtime,max_workers=1)
    w=mgr.create('A task.',output_schema=_typed_schema(),terminal_output=True)
    mgr.shutdown(wait=True)
    cfg.model.max_semantic_responsibilities_per_call=6
    other=WorkerManager(runtime,max_workers=1)
    try:
        other.start(w.worker_id);r=other.wait(w.worker_id,timeout_seconds=10)
        assert r.status=='failed' and 'Durable terminal_output requires split' in r.error
        assert not client.requests
    finally:other.shutdown(wait=True)


def test_typed_terminal_failed_revision_does_not_expose_previous_structured_result(make_config):
    expected={'count':1,'first_test':'old'}
    client=_TypedTerminalClient([{'decision':{'complete':True,'result':expected}},
                                {'decision':{'complete':False,'reason':'New source unavailable.'}}])
    runtime=AgentRuntime(_typed_config(make_config),model_client=client)
    mgr=WorkerManager(runtime,max_workers=1)
    try:
        w=mgr.create('Return typed facts.',output_schema=_typed_schema(),terminal_output=True)
        mgr.start(w.worker_id);assert mgr.wait(w.worker_id,timeout_seconds=20).status=='completed'
        assert mgr.structured_output(w.worker_id)==expected
        mgr.resume(w.worker_id,message='Use the newly specified source instead.')
        r=mgr.wait(w.worker_id,timeout_seconds=20)
        assert r.status=='failed' and 'caller_terminal_incomplete' in r.error
        assert mgr.structured_output(w.worker_id) is None
        events=mgr.events(w.worker_id)
        previous=[e for e in events if e.event_type=='worker_completed']
        assert len(previous)==1 and previous[0].payload['structured_output']==expected
        assert 'Use the newly specified source instead.' in client.requests[-1]['prompt']
    finally:mgr.shutdown(wait=True)


class _BlockingTypedTerminalClient(_TypedTerminalClient):
    def __init__(self, *, redirect=False):
        super().__init__([{'decision':{'complete':True,'result':{'count':2,'first_test':'revised'}}}])
        self.started=threading.Event();self.first=True;self.redirect=redirect

    def send_completion(self,payload,*,cancel_check=None,**kwargs):
        if payload['contract']=='caller_terminal_result_v1' and self.first:
            self.first=False;self.requests.append(payload);self.started.set()
            deadline=time.monotonic()+10
            while time.monotonic()<deadline:
                if cancel_check is not None and cancel_check():
                    raise ModelCallPreempted('typed terminal control observed')
                time.sleep(.005)
            raise AssertionError('Missing typed terminal cancellation/preemption')
        if payload['contract']=='caller_terminal_result_v1' and self.redirect:
            assert 'new exact typed direction' in payload['prompt']
        return super().send_completion(payload,cancel_check=cancel_check,**kwargs)


def test_typed_terminal_cancellation_cannot_publish_a_result(make_config):
    client=_BlockingTypedTerminalClient()
    runtime=AgentRuntime(_typed_config(make_config),model_client=client)
    mgr=WorkerManager(runtime,max_workers=1)
    try:
        w=mgr.create('Return typed facts.',output_schema=_typed_schema(),terminal_output=True)
        mgr.start(w.worker_id);assert client.started.wait(10)
        mgr.cancel(w.worker_id,reason='Stop typed result now');r=mgr.wait(w.worker_id,timeout_seconds=20)
        assert r.status=='canceled' and mgr.structured_output(w.worker_id) is None
        assert not any(e.event_type=='worker_completed' for e in mgr.events(w.worker_id))
        assert client.terminal_calls==0
    finally:mgr.shutdown(wait=True)


def test_typed_terminal_preempted_by_new_control_preserves_schema(make_config):
    client=_BlockingTypedTerminalClient(redirect=True)
    runtime=AgentRuntime(_typed_config(make_config),model_client=client)
    mgr=WorkerManager(runtime,max_workers=1)
    try:
        w=mgr.create('Return typed facts.',output_schema=_typed_schema(),terminal_output=True)
        mgr.start(w.worker_id)
        assert client.started.wait(10)
        mgr.message(w.worker_id,'new exact typed direction')
        result=mgr.wait(w.worker_id,timeout_seconds=20)
        assert result.status=='completed',result.error
        assert mgr.structured_output(w.worker_id)=={'count':2,'first_test':'revised'}
        requests=[x for x in client.requests if x['contract']=='caller_terminal_result_v1']
        assert len(requests)==2
        assert requests[0]['json_schema']==requests[1]['json_schema']
        assert 'new exact typed direction' in requests[-1]['prompt']
        assert sum(e.event_type=='worker_completed' for e in mgr.events(w.worker_id))==1
    finally:
        mgr.shutdown(wait=True)
