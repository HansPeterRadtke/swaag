# Provider-native tool identity: source-tested transport safety boundary

The deployed Thor llama.cpp server's actual source exposes native Chat
Completions `delta.tool_calls` with a provider-generated function-call ID,
index, function name and streamed argument fragments. This does **not** mean
SWAAG currently offers native function tools: its established working
agent protocol sends a typed JSON-schema **content** result, including
`tool_calls`, and uses SWAAG's own durable internal tool execution IDs.
Those content-field identities are not provider-generated function-call
IDs, and a later `role=tool` response may not be forged without an exact
matching original native assistant function call.

The new `swaag.native_tool_protocol.NativeToolCallAccumulator` reads
provider-native API frames as an untrusted transport input, not as an
instruction to execute a tool. It only accepts explicitly indexed,
contiguous, bounded calls with real nonempty provider-issued IDs,
consistent function names, and complete JSON **object** arguments. It
rejects missing, duplicate or conflicting IDs; out-of-range indices;
unsupported call kinds; malformed or duplicate-key JSON; non-finite
numbers, including float overflow; unbounded argument strings; and
incomplete streams. Interleaved calls with different indices are
reassembled independently without inventing an ID or silently reordering
arguments. A source-limited metadata projection includes the original
provider ID, name, index, argument length and SHA-256; no model prompt or
user content is printed by the regression suite.

`LlamaCppClient` now recognizes **actual native** `delta.tool_calls`
or `message.tool_calls` in provider responses. If they arrive under the
current JSON-content action protocol, it raises a typed
`ModelNativeToolResponseUnsupported` before any execution or synthetic
`role=tool` message. The controller stores the actual provider-generated
call IDs, exact original accepted native stream fragments, bounded
reconstructed argument JSON and hashes in its private,
hash-linked original `model_call_failed` event, labels that the model HTTP
request **was sent**, records `native_tool_dispatch_allowed=false`, and
suppresses automatic retransmission of that already-completed provider
effect. Incorrect partial streams similarly fail closed. The original
source event can be reloaded in a fresh process without running the tool
or contacting the provider. Text content that merely **contains** a JSON
property named `tool_calls` remains subject to the original normal schema
validator and cannot accidentally activate native execution.

These are provider-message identity and reliability safeguards, **not**
a full native tool-action adapter or a demonstrated model-generated tool
call on the actual deployed Qwen model. The server-side C++ source and
model-facing template were inspected separately, but a new end-to-end
native model task must be broker-admitted, explicitly offered a scoped
function-tool schema, independently verify the generated ID and exact
request/response pairing, enforce existing per-tool permissions and
side-effect authority, and test cancellation, reconnect and replay before
SWAAG is allowed to dispatch provider-native calls. The current durable
JSON schema tool/action path is unchanged and remains the default. No
model service, account, Voice Assistant deployment, website or real
external effect was modified by these parser-only tests.

Source tests use actual OpenAI-compatible SSE-frame shapes, fragmented
argument assembly, distinct native function-call IDs, conflicting IDs,
incomplete JSON, invalid index/type/name, duplicate tool IDs and keys,
large arguments, text-only responses and the runtime's original durable
no-retry failure event. They are deterministic fixtures without resident
model inference, not acceptance evidence for any native agent task.
