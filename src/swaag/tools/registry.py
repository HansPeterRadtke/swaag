from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor, wait
import math
from typing import Callable, Iterable, Mapping

from swaag.config import AgentConfig
from swaag.delegated_tools import DelegatedToolSpec
from swaag.environment.environment import AgentEnvironment
from swaag.tools.base import SemanticCallRequest, Tool, ToolContext, ToolDeadlineExceeded, ToolValidationError
from swaag.tools.shared_knowledge import SHARED_KNOWLEDGE_TOOLS
from swaag.tools.agent_workspace import AGENT_WORKSPACE_TOOLS
from swaag.tools.artifacts import ARTIFACT_TOOLS
from swaag.tools.attachments import ATTACHMENT_TOOLS
from swaag.tools.builtin import BUILTIN_TOOLS
from swaag.history_quarantine import deletion_candidate_observed
from swaag.tools.history import HISTORY_TOOLS, HistorySearchTool, HistoryWindowTool, HistoryAnalyzeTool
from swaag.tools.prompt_instructions import PROMPT_INSTRUCTION_TOOLS
from swaag.tools.background_work import BACKGROUND_WORK_TOOLS
from swaag.tools.questions import QUESTION_TOOLS
from swaag.tools.progress import PROGRESS_TOOLS
from swaag.tools.shared_state import SHARED_STATE_TOOLS
from swaag.tools.terminal import TERMINAL_TOOLS
from swaag.tools.control import CONTROL_TOOLS
from swaag.tools.orchestration import ORCHESTRATION_TOOLS
from swaag.types import SessionState, ToolExecutionResult, ToolInvocation, ToolKind


_HISTORY_INSPECTION_TYPES = (HistorySearchTool, HistoryWindowTool, HistoryAnalyzeTool)


class LoadToolsTool(Tool):
    name = "load_tools"
    description = "Load exact schemas for semantically selected capabilities from the compact capability index."
    usage_guidance = (
        "Use when the task needs a capability whose full schema is not currently loaded. "
        "Request only tools relevant to the next work; loaded schemas become available on the next model action."
    )
    kind = "pure"
    input_schema = {
        "type": "object",
        "properties": {
            "tool_names": {
                "type": "array",
                "items": {"type": "string"},
            }
        },
        "required": ["tool_names"],
        "additionalProperties": False,
    }

    def __init__(self, registry: "ToolRegistry"):
        self._registry = registry

    def validate(self, raw_input: dict) -> dict:
        names = raw_input.get("tool_names")
        if not isinstance(names, list) or not names:
            raise ToolValidationError("load_tools.tool_names must be a non-empty array")
        cleaned: list[str] = []
        for value in names:
            if not isinstance(value, str) or not value.strip():
                raise ToolValidationError("load_tools.tool_names must contain non-empty strings")
            name = value.strip()
            if name == self.name:
                continue
            if name not in cleaned:
                cleaned.append(name)
        if not cleaned:
            raise ToolValidationError("load_tools requires at least one non-discovery capability name")
        return {"tool_names": cleaned}

    def execute(self, validated_input: dict, context: ToolContext) -> ToolExecutionResult:
        enabled = {
            tool.name: tool
            for tool in self._registry.enabled_domain_tools(
                context.config,
                runtime_capabilities=context.runtime_capabilities,
            )
        }
        delegated = {tool.name: tool for tool in context.delegated_tools}
        requested = list(validated_input["tool_names"])
        selected = [name for name in requested if name in enabled or name in delegated]
        unavailable = [
            name for name in requested if name not in enabled and name not in delegated
        ]
        output = {
            "selected_tool_names": selected,
            "unavailable_tool_names": unavailable,
        }
        if not selected:
            detail = "No requested capabilities are currently enabled by configuration and policy."
        else:
            detail = "Loaded for subsequent actions: " + ", ".join(selected)
        if unavailable:
            detail += "; unavailable: " + ", ".join(unavailable)
        return ToolExecutionResult(self.name, output, detail)


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        for tool in tools or [
            *AGENT_WORKSPACE_TOOLS,
            *SHARED_KNOWLEDGE_TOOLS,
            *BUILTIN_TOOLS,
            *HISTORY_TOOLS,
            *PROMPT_INSTRUCTION_TOOLS,
            *QUESTION_TOOLS,
            *PROGRESS_TOOLS,
            *BACKGROUND_WORK_TOOLS,
            *SHARED_STATE_TOOLS,
            *ARTIFACT_TOOLS,
            *ATTACHMENT_TOOLS,
            *TERMINAL_TOOLS,
            *CONTROL_TOOLS,
            *ORCHESTRATION_TOOLS,
        ]:
            self.register(tool)
        if "load_tools" not in self._tools:
            self.register(LoadToolsTool(self))

    def register(self, tool: Tool) -> None:
        if tool.layer != "system":
            raise ValueError(
                f"ToolRegistry accepts repository-owned system tools only: {tool.name}"
            )
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool registration: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"Unknown tool: {name}") from exc

    def registered_names(self) -> frozenset[str]:
        return frozenset(self._tools)

    def system_tool_names(self) -> frozenset[str]:
        return frozenset(self._tools)

    def enabled_system_tools(
        self,
        config: AgentConfig,
        *,
        runtime_capabilities: Mapping[str, object] | None = None,
    ) -> list[Tool]:
        return self.enabled_domain_tools(
            config, runtime_capabilities=runtime_capabilities
        )

    def enabled_domain_tools(
        self,
        config: AgentConfig,
        *,
        runtime_capabilities: Mapping[str, object] | None = None,
    ) -> list[Tool]:
        capabilities = runtime_capabilities or {}
        tools = [self.get(name) for name in config.tools.enabled if name != "load_tools"]
        result: list[Tool] = []
        for tool in tools:
            if (
                tool.required_runtime_capability is not None
                and tool.required_runtime_capability not in capabilities
            ):
                continue
            if not tool.available(config):
                continue
            if tool.kind == "stateful" and not config.tools.allow_stateful_tools:
                continue
            if tool.kind == "side_effect" and not config.tools.allow_side_effect_tools:
                continue
            result.append(tool)
        return result

    def enabled_tools(
        self,
        config: AgentConfig,
        *,
        runtime_capabilities: Mapping[str, object] | None = None,
    ) -> list[Tool]:
        loader = [self.get("load_tools")] if config.tools.staged_discovery else []
        return [
            *loader,
            *self.enabled_domain_tools(
                config, runtime_capabilities=runtime_capabilities
            ),
        ]

    def prompt_tuples(
        self,
        config: AgentConfig,
        *,
        runtime_capabilities: Mapping[str, object] | None = None,
    ) -> list[tuple[str, str, dict, str]]:
        """Compatibility/full-registry view. Production action loops use staged schemas."""
        return [
            tool.prompt_tuple()
            for tool in self.enabled_tools(
                config, runtime_capabilities=runtime_capabilities
            )
        ]

    def staged_prompt_tuples(
        self,
        config: AgentConfig,
        selected_names: Iterable[str],
        delegated_tools: Iterable[DelegatedToolSpec] = (),
        *,
        runtime_capabilities: Mapping[str, object] | None = None,
    ) -> list[tuple[str, str, dict, str]]:
        selected = set(selected_names)
        loader = (
            [self.get("load_tools").prompt_tuple()]
            if config.tools.staged_discovery
            else []
        )
        return [
            *loader,
            *[
                tool.prompt_tuple()
                for tool in self.enabled_domain_tools(
                    config, runtime_capabilities=runtime_capabilities
                )
                if tool.name in selected
            ],
            *[tool.prompt_tuple() for tool in delegated_tools if tool.name in selected],
        ]

    def capability_index(
        self,
        config: AgentConfig,
        delegated_tools: Iterable[DelegatedToolSpec] = (),
        *,
        runtime_capabilities: Mapping[str, object] | None = None,
    ) -> list[tuple[str, str, str]]:
        return [
            *[
                (tool.name, tool.description, tool.usage_guidance)
                for tool in self.enabled_domain_tools(
                    config, runtime_capabilities=runtime_capabilities
                )
            ],
            *[
                (name, description, guidance)
                for name, description, _schema, guidance in (
                    tool.prompt_tuple() for tool in delegated_tools
                )
            ],
        ]

    def tool_names(
        self,
        config: AgentConfig,
        *,
        runtime_capabilities: Mapping[str, object] | None = None,
    ) -> list[str]:
        return [
            tool.name
            for tool in self.enabled_tools(
                config, runtime_capabilities=runtime_capabilities
            )
        ]

    def prepare(
        self,
        name: str,
        raw_input: dict,
        config: AgentConfig,
        session_state: SessionState,
        *,
        semantic_call: Callable[[SemanticCallRequest], dict] | None = None,
        delegated_tools: Iterable[DelegatedToolSpec] = (),
        runtime_capabilities: Mapping[str, object] | None = None,
        tool_call_id: str | None = None,
    ) -> tuple[Tool, ToolContext, ToolInvocation]:
        tool = self.get(name)
        inspection_only = deletion_candidate_observed(config.sessions.root)
        if inspection_only and type(tool) not in _HISTORY_INSPECTION_TYPES:
            raise RuntimeError("Staged history deletion candidate is read-only; ordinary tools are refused")
        capabilities = {} if inspection_only else dict(runtime_capabilities or {})
        configured_names = set(config.tools.enabled)
        if name != "load_tools" and name not in configured_names:
            raise PermissionError(f"Tool is not enabled by configuration: {name}")
        if not tool.available(config):
            raise RuntimeError(f"Tool is unavailable in the current environment: {name}")
        if (
            tool.required_runtime_capability is not None
            and tool.required_runtime_capability not in capabilities
        ):
            raise RuntimeError(
                f"Tool lacks required runtime capability: {name} requires "
                f"{tool.required_runtime_capability}"
            )
        session_copy = copy.deepcopy(session_state)
        context = ToolContext(
            config=config,
            session_state=session_copy,
            environment=None if inspection_only else AgentEnvironment(config, session_copy),
            semantic_call=None if inspection_only else semantic_call,
            delegated_tools=() if inspection_only else tuple(delegated_tools),
            runtime_capabilities=capabilities,
            tool_call_id=tool_call_id,
            history_inspection_only=inspection_only,
        )
        validated = tool.validate(raw_input)
        effective_kind = tool.effective_kind(validated)
        if effective_kind == "stateful" and not config.tools.allow_stateful_tools:
            raise PermissionError(f"Tool disabled by policy: {name}")
        if effective_kind == "side_effect" and not config.tools.allow_side_effect_tools:
            raise PermissionError(f"Tool disabled by policy: {name}")
        invocation = ToolInvocation(tool_name=name, raw_input=raw_input, validated_input=validated)
        return tool, context, invocation

    def execute_prepared(
        self, tool: Tool, context: ToolContext, invocation: ToolInvocation, *,
        before_dispatch: Callable[[], None] | None = None,
        before_effectful_threaded_submit: Callable[[ToolKind], None] | None = None,
        on_controller_deadline: Callable[[ToolDeadlineExceeded], None] | None = None,
    ) -> ToolExecutionResult:
        if context.history_inspection_only:
            if (type(tool) not in _HISTORY_INSPECTION_TYPES
                    or context.environment is not None or context.semantic_call is not None):
                raise RuntimeError("Invalid quarantined history inspection context")
        elif deletion_candidate_observed(context.config.sessions.root):
            raise RuntimeError("Staged history deletion candidate is read-only; prepared execution is refused")
        timeout = tool.execution_timeout_seconds(context)
        if timeout is None:
            # Runtime-backed semantic tools own individually bounded model calls and
            # must remain on the runtime thread for cancellation and durable events.
            if before_dispatch is not None:
                before_dispatch()
            # Caller-managed timeouts still execute real stateful effects.
            # Persist the same write-ahead intent as the threaded path before
            # entering the tool; otherwise a process death after the effect
            # but before its result silently permits an unsafe replay.
            kind = tool.effective_kind(invocation.validated_input)
            if kind in {"stateful", "side_effect"} and before_effectful_threaded_submit is not None:
                before_effectful_threaded_submit(kind)
            result = tool.execute(invocation.validated_input, context)
            if not isinstance(result, ToolExecutionResult):
                raise TypeError(f"Tool {tool.name} returned invalid result type: {type(result).__name__}")
            tool.validate_output(result.output)
            return result

        # Validate before submitting: invalid configuration must not start
        # an effectful invocation. Waiting for completion separately also
        # distinguishes a tool-raised TimeoutError from the controller deadline.
        timeout_seconds = float(timeout)
        if isinstance(timeout, bool) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError(f"Tool execution timeout must be finite and positive: {tool.name}={timeout_seconds}")
        kind = tool.effective_kind(invocation.validated_input)
        executor = ThreadPoolExecutor(max_workers=1)
        should_wait = True
        try:
            # The runtime's journal callback must finish before the callable
            # can start. A failed append cannot authorize submission.
            if before_dispatch is not None:
                before_dispatch()
            if kind in {"stateful", "side_effect"} and before_effectful_threaded_submit is not None:
                before_effectful_threaded_submit(kind)
            future = executor.submit(tool.execute, invocation.validated_input, context)
            done, _ = wait((future,), timeout=timeout_seconds)
            if future not in done:
                canceled = future.cancel()
                should_wait = False
                deadline = ToolDeadlineExceeded(tool.name, timeout_seconds=timeout_seconds,
                                                tool_kind=kind, canceled_before_start=canceled)
                # Record provenance at the controller, not from an arbitrary
                # exception of the same type raised by the callable.
                if on_controller_deadline is not None:
                    on_controller_deadline(deadline)
                raise deadline
            result = future.result()
        finally:
            executor.shutdown(wait=should_wait, cancel_futures=not should_wait)
        if not isinstance(result, ToolExecutionResult):
            raise TypeError(f"Tool {tool.name} returned invalid result type: {type(result).__name__}")
        tool.validate_output(result.output)
        return result

    def dispatch(
        self,
        name: str,
        raw_input: dict,
        config: AgentConfig,
        session_state: SessionState,
        *,
        semantic_call: Callable[[SemanticCallRequest], dict] | None = None,
        delegated_tools: Iterable[DelegatedToolSpec] = (),
        runtime_capabilities: Mapping[str, object] | None = None,
        tool_call_id: str | None = None,
    ) -> tuple[ToolInvocation, ToolExecutionResult]:
        tool, context, invocation = self.prepare(
            name,
            raw_input,
            config,
            session_state,
            semantic_call=semantic_call,
            delegated_tools=delegated_tools,
            runtime_capabilities=runtime_capabilities,
            tool_call_id=tool_call_id,
        )
        result = self.execute_prepared(tool, context, invocation)
        return invocation, result
