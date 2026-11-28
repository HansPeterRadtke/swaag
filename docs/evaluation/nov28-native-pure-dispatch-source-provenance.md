# Native provider function execution: deliberately narrow, verified PURE calculator bridge

This SWAAG core source increment adds a **default-off, explicitly invoked**
`execute_verified_native_pure_tool_once` helper. It performs a meaningful
missing piece of the native tool pipeline: one permitted calculator function
is executed by the **actual registered SWAAG CalculatorTool**, with the
provider-issued native call ID and every tool event recorded in the existing
durable, hash-linked session, then translated to exact OpenAI-compatible
assistant/function and tool-result messages. It does not duplicate the
calculator implementation or silently bypass the existing `ToolRegistry`
input-schema, configuration, environment and execution safeguards.

The helper **does not** run in SWAAG's current production JSON-schema agent
loop; no provider-generated native call from the real Qwen model has yet
been accepted through it. All successful executions in this release are
**synthetic provider-response fixtures plus actual registered local PURE
tool invocations**, not a live native-model end-to-end demonstration.
The previous genuine one-use native-function probe was denied by the
resource broker; it remains unstarted and must not be replayed or routed
around. The owner-approved read-only source-audit multi-step model tasks
from the previous receipts remain separate original evidence.

For a future runtime to use the helper, it must first obtain a genuinely
model-originated and explicitly accepted native response event with a
matching earlier `model_request_sent` event that actually advertised
**the exact registered calculator function input schema** and made the
native tool choice explicit. The response must reference the prior model
request's original event hash, have matching call IDs and a complete
provider-native tool identity/argument digest. A bare string containing a
tool name, a provider ID generated locally, or a source event with an
acceptance flag but no matching native request is **insufficient**. Before
any execution, the helper also checks the immutable original session's
contiguous sequence, hash links, current/latest native response, and
session identity, so old requests cannot be replayed after a new user
instruction or control event changes the session.

Execution requires **all** of: `native_execution_opt_in=True`, an explicit
live callback proving cancellation authority, a singleton original tool
call, an exactly one-name allowed function set containing only the
registered calculator, configuration disabling both side-effect and
stateful tools, and the original function schema matching the current
registered schema. Strict JSON object arguments, original provider ID
syntax and closed input-schema validation are required. The experimental
native calculator path imposes an additional small expression length,
node-count, numeric-operand and exponent bound before allowing a potentially
unbounded arithmetic calculation to start; this does not change the
ordinary JSON calculator's existing behavior. All missing permission,
name/schema mismatch, unknown cancellation state, stale source, invalid
arguments, or oversized calculation fail **before** tool dispatch.

The helper obtains SWAAG's existing **nonblocking cross-process session
execution lock** to prevent another worker's live turn from being
interrupted. It checks all durable source events for a prior occurrence of
the provider-native call ID. A previous original tool attempt, including
one interrupted **after** the `tool_called` event and before its result,
causes a deterministic no-replay refusal. After all independent checks, it
commits the `tool_called` source event **before** executing the pure tool;
a successful result is then committed as `tool_result` with the exact
original provider-response and invocation event hashes. A failed/canceled
attempt produces a durable `tool_error` instead of inventing an answer or
retrying an uncertain effect. Only a fully recorded original call/result
pair may be converted by the existing source-linked native
`serialize_verified_native_tool_turn` helper into `assistant` and `tool`
messages that retain the original provider-generated ID.

Focused source tests execute the **real SWAAG registered calculator** on a
read-only arithmetic task and verify the actual numerical output, original
event hashes and separate-runtime history readback. Negative cases include
unadvertised native calls, signed but semantically mismatched provider
requests, refused configuration and extra schema fields, canceled requests,
missing or unknown cancellation authority, a later user control message,
repeated provider IDs within and across runtime instances, an actual failed
calculation with no replay, large/exponent-heavy input refusal, and a
separate process holding the session lock while the native bridge attempts
a nonblocking admission. Those process/model-free tests are not proof of
native Qwen function generation, broad task reliability, or authorized
external side effects.

The remaining production work is a model transport adapter that explicitly
negotiates native function tools with the currently installed backend,
records actual provider-generated native call IDs and complete streamed
arguments as accepted evidence, verifies user/worker authority, and feeds
that event into this helper for **read-only pure** tool execution. Only
after new, broker-admitted, independently verified original tasks and
reconnect/cancellation tests may additional tools or side-effect
capabilities be considered. None of these source-only checks permit
publication, provider account operations, voice/Android changes or edits
to trades, user documents or other projects' resources.

## Extension: one narrowly scoped read-only Python source inspection

A second, independently named opt-in entry point,
`execute_verified_native_source_inspection_once`, uses the same original
provider-native request/response ID, session lock, cancellation, durable
attempt/result and native response-linking contracts. Unlike the PURE
calculator, it admits only the repository-owned
`PythonSourceStructureTool` in its existing **stateful, read-only** mode.
This is intentionally **not** a general stateful-tool permission or a
way to execute arbitrary code. The session configuration must explicitly
enable `python_source_structure`, `allow_stateful_tools=true`,
`allow_side_effect_tools=false`, and a nonempty file `read_roots` set.
The original model request must have advertised the exact current
registered Python source tool schema, and its source event must be the
current authoritative, hash-linked provider response. All other tool
names, delegated tools and same-named substitute tool classes are refused.

After the native call's arguments pass the registered closed schema, the
existing filesystem implementation resolves and checks the source path
against the configured read roots. The original source itself is **parsed
as an AST**, not imported or executed. The result requires original
`file_read_requested` and `filesystem_read` generated events, recorded in
the active session after the native `tool_called` and before the native
`tool_result`. Generated effects, context mutations, additional event
kinds and derived file writes are refused instead of being treated as
read-only. The completed result includes an independently verifiable
source SHA, exact top-level declarations and counts. When the file is
missing, outside scope, a symlink escape or contains invalid Python,
the original native attempted call is recorded as `tool_error` and may
not be replayed with the same provider-issued ID or fabricated as success.

Focused source tests use a real permitted Python file containing top-level
functions and a module-level file-writing statement. They observe the
correct AST names/counts and original filesystem event hashes, while
confirming that no module-level statement is executed, no file is
written and the original source bytes do not change. Distinct negative
tests cover a missing file, an outside-root file, a symlink escape,
invalid source syntax, missing read permission, a widened or altered
schema, a revoked provider acceptance, cancellation and a same-named
malicious replacement tool class. The normal PURE calculator path remains
separately tested and cannot silently gain stateful or side-effect rights.

This is an **actual registered local file-read tool test from synthetic
provider source evidence**, not a claim that the resident model issued or
correctly completed a provider-native read request. Until a separate
broker-admitted, genuinely model-originated native tool round-trip is
independently verified with exact owner/user authority, the two new
helper entry points remain off the production JSON-action path and do
not authorize general native tool execution or external effects.
