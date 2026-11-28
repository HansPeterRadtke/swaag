# SWAAG core: native function-tool IDs on the actually deployed llama.cpp server

**Read-only source finding, not live model acceptance.** The running Thor server
uses llama.cpp at source revision `86b94708f` and exposes a native
OpenAI-compatible Chat Completions endpoint. Its source supports a richer
provider function protocol than SWAAG currently uses. The server's
`tools/server/server-chat.cpp` contains native conversion of assistant
`tool_calls` and `role=tool` / `tool_call_id` input messages, as well as
streamed `delta.tool_calls` carrying index, function name, arguments and the
provider-generated call ID (source sections around lines 164–215 and 558–575).
The installed `tools/server/server-task.cpp` assigns generated tool-call IDs
while incrementally parsing an assistant message, exposes ID/name/argument
call deltas and produces finish reason `tool_calls` for an actual tool result
(source sections around lines 162–230 and 448–495). These are verified
capabilities of **server source**, not measured evidence that this exact Qwen
model will emit a valid native tool call for SWAAG's current tasks.

SWAAG's current `src/swaag/model.py` sends every model action as a portable
`response_format.type=json_schema` request, not as a `tools` array. Its JSON
content parser (`_completion_piece` and `_chat_content`) reads text, not
provider `delta.tool_calls` with their index and call identity. The action
controller then parses its JSON `tool_calls` array and uses SWAAG's own
durable tool execution IDs. Because the outgoing request contains no matching
provider-generated assistant function call, an actual `role=tool` message
would currently fabricate provider provenance. This is why the current role
adapter correctly keeps tool results as labeled, untrusted `user` evidence
rather than constructing a native tool message without a matching call ID.

A separate actual backend `/apply-template` read-only probe with a synthetic
assistant tool call and result verified that the active Qwen template renders
function-call and tool-response tags, **but did not preserve the supplied
synthetic `tool_call_id` in the rendered model prompt**. That does not refute
server-side generated **response** IDs: the installed server C++ source clearly
creates and serializes them in its API. However, loss of a call ID in the
model-facing template means it is especially important to verify provider
request/response correlation at the HTTP API and durable-history boundaries,
not merely search the rendered prompt for an ID.

**Implementation boundary for the owning SWAAG core project:** An explicit
opt-in native tool-action adapter must negotiate provider support and send
only user-authorized tool schemas, without relaxing the existing permission
or side-effect gates. It must correlate each server-generated tool call ID,
function name, index and complete streamed argument bytes with a durable,
validated assistant-call event before performing a tool. Only that exact
matched ID can authorize a subsequent native `tool` response. Missing,
duplicated, truncated, reordered or unknown IDs, invalid arguments, dropped
links on cancellation and restored sessions must be fail-closed. Exact prompt
messages, source hashes, user authority, token-accounting and replay must
retain original native roles and avoid replaying an uncertain provider
side effect. Existing JSON-schema action behavior must remain available
until distinct, broker-admitted, genuinely model-driven read-only source tasks
show that the native API and local model work reliably. No shared server,
Voice Assistant service, website, real account or provider setting was
modified to make this source finding.
