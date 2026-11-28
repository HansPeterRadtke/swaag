"""Strict provider-native streamed function-call identity parsing.

This is a *protocol evidence* component, not authorization to execute a tool.
A provider must send an actual native tool-call id, function name and a
well-formed complete argument object; none may be inferred from prompts,
client-generated event IDs or previous messages. Source permissions and
user authority must be validated by the owning runtime independently.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import copy
import hashlib
import json
import math
import re
from typing import Any


_CALL_ID = re.compile(r"[A-Za-z0-9_-]{1,256}\Z", re.ASCII)
_FUNCTION = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,127}\Z", re.ASCII)


class NativeToolCallProtocolError(ValueError):
    """Malformed, ambiguous or incomplete provider-issued tool identity."""


def _json_arguments_strict(source: str) -> dict[str, Any]:
    def pairs_hook(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise NativeToolCallProtocolError("Duplicate provider argument JSON key")
            obj[key] = value
        return obj

    def no_nonfinite(name):
        raise NativeToolCallProtocolError("Non-finite provider argument literal")

    def bounded_float(number):
        parsed = float(number)
        if not math.isfinite(parsed):
            raise NativeToolCallProtocolError("Non-finite provider argument number")
        return parsed

    try:
        value = json.loads(
            source, object_pairs_hook=pairs_hook,
            parse_constant=no_nonfinite, parse_float=bounded_float,
        )
    except NativeToolCallProtocolError:
        raise
    except (ValueError, OverflowError, UnicodeError, RecursionError) as exc:
        raise NativeToolCallProtocolError("Incomplete or malformed provider argument JSON") from exc
    if not isinstance(value, dict):
        raise NativeToolCallProtocolError("Provider function arguments must be a JSON object")
    return value


@dataclass(frozen=True, slots=True)
class NativeToolCallEvidence:
    index: int
    provider_call_id: str
    function_name: str
    argument_json: str
    arguments: dict[str, Any]

    def bounded_metadata(self) -> dict[str, Any]:
        """Enough to correlate without copying potentially private arguments."""
        return {
            "index": self.index,
            "provider_call_id": self.provider_call_id,
            "function_name": self.function_name,
            "argument_chars": len(self.argument_json),
            "argument_sha256": hashlib.sha256(self.argument_json.encode()).hexdigest(),
        }


@dataclass(slots=True)
class _PartialCall:
    provider_call_id: str | None = None
    function_name: str | None = None
    arguments: list[str] = field(default_factory=list)
    argument_chars: int = 0


class NativeToolCallAccumulator:
    """Incrementally reassemble indexed OpenAI-native function-call deltas.

    Never assign or fabricate missing tool-call IDs. Limit call count, raw
    argument size and events before parsing to bound hostile provider data.
    """
    def __init__(self, *, max_calls: int = 16, max_argument_chars: int = 262_144,
                 max_chunks: int = 4096):
        if not 1 <= max_calls <= 256 or not 1 <= max_argument_chars <= 4_194_304 or not 1 <= max_chunks <= 65_536:
            raise ValueError("Finite native function-tool parsing limits required")
        self.max_calls = max_calls
        self.max_argument_chars = max_argument_chars
        self.max_chunks = max_chunks
        self._chunks = 0
        self._calls: dict[int, _PartialCall] = {}
        # Preserve the exact validated native fields of each original stream
        # fragment separately from the final assembled result, without
        # retaining unrelated provider metadata or unbounded response frames.
        self._fragments: list[dict[str, Any]] = []

    @property
    def saw_any(self) -> bool:
        return bool(self._calls)

    @property
    def validated_native_fragments(self) -> tuple[dict[str, Any], ...]:
        return tuple(copy.deepcopy(self._fragments))

    def add(self, item: dict[str, Any]) -> None:
        choices = item.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        # The default JSON/text path may legitimately carry other choice
        # layouts. Inspect their native-tool shape only if the provider
        # actually emits a native `tool_calls` field. Do not reject unrelated
        # JSON content or existing multi-choice text APIs.
        if not any(
            isinstance(choice, dict)
            and isinstance(choice.get("delta") or choice.get("message"), dict)
            and ("tool_calls" in (choice.get("delta") or choice.get("message")))
            for choice in choices
        ):
            return
        if (len(choices) != 1 or not isinstance(choices[0], dict)
                or type(choices[0].get("index", 0)) is not int
                or choices[0].get("index", 0) != 0):
            raise NativeToolCallProtocolError("Ambiguous provider completion choice indices")
        msg = choices[0].get("delta")
        if msg is None:
            msg = choices[0].get("message")
        if not isinstance(msg, dict):
            return
        deltas = msg.get("tool_calls")
        if deltas is None:
            return
        if not isinstance(deltas, list) or not deltas:
            raise NativeToolCallProtocolError("Empty or invalid provider tool-call delta list")
        for delta in deltas:
            self._chunks += 1
            if self._chunks > self.max_chunks:
                raise NativeToolCallProtocolError("Too many streamed provider tool-call chunks")
            if not isinstance(delta, dict):
                raise NativeToolCallProtocolError("Provider tool-call delta must be an object")
            index = delta.get("index")
            if type(index) is not int or not 0 <= index < self.max_calls:
                raise NativeToolCallProtocolError("Invalid provider function-call index")
            part = self._calls.setdefault(index, _PartialCall())
            if len(self._calls) > self.max_calls:
                raise NativeToolCallProtocolError("Too many provider function calls")
            call_id = delta.get("id")
            if call_id is not None:
                if not isinstance(call_id, str) or not _CALL_ID.fullmatch(call_id):
                    raise NativeToolCallProtocolError("Invalid provider-generated function-call ID")
                if part.provider_call_id not in (None, call_id):
                    raise NativeToolCallProtocolError("Conflicting provider-generated function-call ID")
                part.provider_call_id = call_id
            kind = delta.get("type")
            if kind is not None and kind != "function":
                raise NativeToolCallProtocolError("Only function tool-call type is supported")
            fragment = {"index": index}
            if call_id is not None:
                fragment["id"] = call_id
            if kind is not None:
                fragment["type"] = kind
            function = delta.get("function")
            if function is None:
                self._fragments.append(fragment)
                continue
            if not isinstance(function, dict):
                raise NativeToolCallProtocolError("Provider function payload must be an object")
            name = function.get("name")
            if name is not None:
                if not isinstance(name, str) or not _FUNCTION.fullmatch(name):
                    raise NativeToolCallProtocolError("Invalid provider function name")
                if part.function_name not in (None, name):
                    raise NativeToolCallProtocolError("Conflicting provider function name")
                part.function_name = name
            raw = function.get("arguments")
            if raw is not None:
                if not isinstance(raw, str):
                    raise NativeToolCallProtocolError("Provider function argument delta must be text")
                part.argument_chars += len(raw)
                if part.argument_chars > self.max_argument_chars:
                    raise NativeToolCallProtocolError("Provider function argument payload exceeds limit")
                part.arguments.append(raw)
            original_function = {}
            if name is not None:
                original_function["name"] = name
            if raw is not None:
                original_function["arguments"] = raw
            fragment["function"] = original_function
            self._fragments.append(fragment)

    def finish(self) -> tuple[NativeToolCallEvidence, ...]:
        if not self._calls:
            return ()
        if set(self._calls) != set(range(len(self._calls))):
            raise NativeToolCallProtocolError("Noncontiguous provider function-call indices")
        output = []
        ids = set()
        for index in sorted(self._calls):
            part = self._calls[index]
            if not part.provider_call_id or not part.function_name:
                raise NativeToolCallProtocolError("Missing actual provider-generated tool ID or function name")
            if part.provider_call_id in ids:
                raise NativeToolCallProtocolError("Duplicate provider-generated function-call ID")
            ids.add(part.provider_call_id)
            raw = "".join(part.arguments)
            if not raw:
                raise NativeToolCallProtocolError("Provider function argument JSON missing")
            args = _json_arguments_strict(raw)
            output.append(NativeToolCallEvidence(index, part.provider_call_id, part.function_name, raw, args))
        return tuple(output)
