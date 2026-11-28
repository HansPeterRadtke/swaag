# Native function-result message serialization — exact-source evidence, no execution

SWAAG core now has a standalone, **transport-only** native tool-result
serializer at `src/swaag/native_tool_messages.py`. It is intentionally
**not enabled as a model-action adapter**. The current working JSON-schema
content/tool-call path, its prompts, permissions, tokens and completed
user-task behavior remain unchanged. No native provider function was
executed, and no production account or service was modified by adding it.

The serializer accepts only parsed `NativeToolCallEvidence` entries from the
provider-native stream plus a **complete original, hash-linked durable
SWAAG session event sequence**, the exact accepted provider-response event
hash and a nonempty permitted function catalog. Each source session event
must have the correct schema, contiguous sequence, session identity and
hash/previous-hash integrity; unbounded event iterators are stopped at the
explicit maximum without first materializing their full contents. The
provider response itself must be a `model_response_received` event with
`native_tool_action_accepted=true` and a typed list of original provider
call IDs/names/argument hashes that exactly matches the accumulator. This
accepted-provider event shape is **not currently emitted** by SWAAG's
normal JSON-action protocol; the new helper therefore cannot be invoked
successfully on an existing unverified provider function-call failure.

For each distinct provider-generated call ID, there must be **exactly one**
original authorized `tool_called` event with the exact same function name,
parsed function arguments and accepted provider-response event hash, then
**exactly one** `tool_result` event with matching original invocation event
hash. Unknown, duplicated, missing, prematurely ordered, cross-session,
wrong-named, modified or unpermitted tools fail closed. The source output
must serialize to finite JSON and fit the explicit maximum; neither input
nor tool result is truncated to make an invalid or oversized call appear to
fit. Provider IDs are validated as bounded strings, never invented from
SWAAG's internal event IDs, and individual function inputs are re-parsed to
ensure the byte-identical original argument JSON agrees with parsed content.

Only after these conditions does the **pure** serializer produce the exact
OpenAI-compatible native messages: one assistant message with `tool_calls`
and the original provider-issued IDs, followed by one `role=tool` message
for each original call whose `tool_call_id` matches its real provider ID.
Original provider call order is preserved, even if independently recorded
tool results completed in a different order. The return value contains a
compact per-result audit projection: original session, provider response
hash, invocation/result sequences and hashes, provider argument SHA and
the resulting model-visible tool response SHA. It does **not** call a model,
execute a tool, acquire new authority, assign provider IDs or send any of
these messages. A valid local event chain is integrity evidence, not proof
that external provider generation or user authorization happened: only the
future owning runtime may create the accepted-provider event after both
are independently established.

Source tests include permitted and unpermitted functions, interleaved call
IDs, reversed tool-result completion order, original source event tampering,
missing/duplicated/orphaned results, modified parsed inputs, nonexistent or
wrong accepted response hashes, corrupt session sequence and identity,
non-finite tool outputs, source event/response size caps, and Unicode
content. This deliberately prevents older failed or foreign native calls
from silently becoming a usable tool result through a guessed assistant
message. Tested source invariants are not a real native tool execution demo.

A separate **read-only** `/apply-template` probe against the actually
installed resident Qwen Coder server fed these synthetic, fully matched
assistant and tool messages without inference. The active template rendered
function-call and tool-response tags and included the original source
result content, but **did not include the provider call ID in model-facing
prompt text**. It retained the ID in the outgoing API messages. Therefore,
actual native-call matching must be based on durable HTTP/API metadata, not
on prompt-text matching. This verification does **not** prove that the
resident model itself will generate a native function call.

A further, separately frozen one-use probe offered the actual resident
model a read-only calculator **function declaration**, with no executable
tool dispatcher, to qualify provider-generated function IDs. The resource
broker refused the reservation with a diagnostic error. The original probe
was **not sent** to the provider and its one-use marker was not created;
the denial was neither retried nor routed around. The capability therefore
remains unverified on the actual model, pending a separately permitted
fresh broker-admitted experiment. No original provider effects were
replayed and no shared model user was displaced.

The next engineering gate for actual native execution is explicit feature
negotiation, real provider-originated call ID and complete argument capture,
owner/user permission and side-effect checks, durable accepted-response
source events, dispatched-tool source-event IDs and exact native result
pairing, with cancellation/reconnect/replay and model-token budgeting
checked on real permitted tasks. **None** of these transport-only source
tests can substitute for that end-to-end acceptance.
