# Native function tool round-trip: loopback-source-only SWAAG agent acceptance

A new **opt-in, loopback-only** `execute_native_readonly_loopback_once` helper in
`src/swaag/native_loopback_agent.py` connects the previously separate native
function parser and source-provenance tool bridge. This is an independent
library-level experimental workflow, **not** the default SWAAG JSON-action
controller or a replacement for its working CLI. No real resident Qwen model,
external account, website, financial operation, shell or Android/voice service
is contacted by this workflow's source tests. Only a fresh private HTTP server
bound to the numeric `127.0.0.1` loopback address produces the simulated
OpenAI-compatible streaming model result.

The new workflow uses the **actual first-party** `LlamaCppClient` HTTP/SSE
transport and only the **exact repository-owned** calculator or
`python_source_structure` tool. It refuses any unknown, delegated,
substituted, state-changing, privileged or side-effect tool. The caller must
opt in explicitly, supply a current cancellation callback, choose a single
original function and operate in a fresh, single-writer durable session.
Configuration must explicitly enable exactly the intended tool's authority:
calculator with stateful/side-effect tools disabled, or the Python source AST
reader with scoped read roots, stateful reads enabled and side effects
disabled. The source reader never imports or executes Python code. Existing
input-schema, filesystem, tool-generated-event, session-lock and no-replay
protections remain active; no parallel substitute tool implementation is
created.

Before making **any** inference request, the workflow validates the exact
model profile and native template from a local, read-only `/props` endpoint;
asks `/apply-template` to render the **actual user/system roles plus the
single advertised function schema**; and asks the local `/tokenize` endpoint
for an **exact source-reported model-context token count**. It checks the
unchanged model/template identity after tokenization, the configured context
limit and source-declared maximum context against the bounded model-output
allowance and safety margin. A missing or changed template, unauthorized
model profile, oversized input, unverified tokenizer response, redirect or
metadata read failure fails **before** creating an original model-request
event. Metadata requests are direct/unproxied, never follow redirects and
have bounded response sizes. The actual original model POST also uses a
private non-proxying HTTP session and rejects redirects. Other hosts,
non-numeric addresses and even private LAN endpoints are refused: a future
real model must use a distinct, separately broker-admitted adapter rather
than bypassing this explicit loopback guard.

Once model-source and token budgets are verified, the original exact model
request, advertised schema, roles and token budget are **persisted before**
issuing the one provider-format HTTP model POST. The first-party streaming
parser reconstructs original provider-issued function-call ID, name and raw
argument fragments. Native execution is authorized only after the server
returns one complete call with `finish_reason=tool_calls` **and** the SSE
`[DONE]` terminal marker. Wrong function, conflicting call ID, malformed
argument, plain-text answer, incomplete stream, callback failure and network
error produce a durable, no-retry model failure, not an invented result or
automatic second request. The original bounded native fragments and their
actual sent/uncertain transport status are retained in the private failure
record for later source audit.

A successful native response is recorded with an explicit accepted flag,
original request-event hash, real call ID, bounded argument hash and source
fragments. Only **then** is the real SWAAG registered tool invoked once
through the existing provenance/permission bridge. This commits durable
`tool_called`, optional real file-read events, and `tool_result` or
`tool_error` with exact request/response/invocation event hashes. The
resulting `assistant` function-call and `role=tool` message pair preserves
the original provider-generated ID, not a guessed local message ID. Source
hash-chain verification and a separate `AgentRuntime` re-read of the
original session must match. An interrupted or completed native call ID
cannot be reused automatically, even after a fresh process reconnects.

A new test module runs an **actual local HTTP request** through the first-party
client, rather than monkeypatching the model's streaming parser. The server
emits OpenAI-compatible SSE frames with fragmented native function IDs and
arguments, real terminal markers and a simulated usage receipt. The test
then executes the real local calculator with an independently checked
answer, and the actual AST reader on a permitted Python source file with
exact counts, source SHA and original file-read events. Negative tests cover
unadvertised function names, malformed IDs, plain text, premature end,
missing `[DONE]`, HTTP redirect, incompatible or changing template/model,
invalid or excessive token budgets, cancellation after the provider request,
blocked filesystem paths, proxy-environment injection and session replay.
The source tests use small, exact, model-free local fixtures; all source
files and prior resident model experiments remain intact.

**Scope limitation:** The test server's reported token count is authoritative
only *for that simulated server*. This does not measure Qwen's true model
context, generated-token accuracy, latency, task success or correctness. The
existing real-model source-audit successes remain independent, separately
recorded evidence; they used the established JSON-action path. This new
original native tool chooser remains default-off and stops after the tool-result
messages. A **separately opt-in**, tested native conversation extension can
continue to a final model reply using exact original assistant and tool
messages; neither route is activated in the ordinary production CLI. They
do not provide native model delegation or general autonomous reliability. The original denied real native-model
probe remains unsent and must not be replayed. A future real provider-native
run requires a **new** approved, resource-broker-admitted task and independent
permission, model-origin and source/round-trip acceptance evidence.


## November 29 continuation: second native model response and safe reconnect

The same first-party localhost HTTP/SSE test transport now also provides
`execute_native_readonly_loopback_round_trip_once`. After one source-verified
native provider call and one actual registered read-only tool result, it
reconstructs an **OpenAI-compatible assistant/tool conversation** that
includes the original provider's function-call ID, exact argument JSON and
canonical source-backed tool output. Its second model request contains four
actual native role messages—`system`, `user`, `assistant` with `tool_calls`,
and `tool` with the matching `tool_call_id`—but does **not** advertise any
new callable tools. The complete original model request, tool-result source
hash and an independently counted second context budget are persisted before
sending the second HTTP request. The result is one final assistant-text
response recorded with its original request hash, completion timing, token
usage when returned, and exact prior tool-result hash. This is a real
localhost HTTP two-request sequence, **not** an actual resident Qwen
inference or a production orchestrator feature.

The final response is accepted only when its stream terminates with both
`finish_reason=stop` and the exact SSE `[DONE]` marker, and its content is
nonempty and bounded. The strict terminal-marker requirement applies to this
explicit private loopback response only; it does not silently change normal
SWAAG model transports. An unexpected second native function call, malformed
stream, missing terminal marker, wrong finish reason, cancelled output or
provider connection problem is preserved as an **uncertain original model
effect**. The controller records a durable `model_call_failed` event with
`automatic_retry_suppressed=true`. The already executed tool is never run
again and the uncertain final provider request is never resent.

An additional explicit recovery path,
`resume_verified_native_loopback_final_answer_once`, addresses a different
failure boundary: the actual tool may have completed and produced a durable
result, but model-source metadata might have become unavailable, the second
context budget might have exceeded the limit, or a cancellation might have
been requested **before** the second HTTP model request was issued. Only in
this no-second-request case, a separately reauthorized fresh runtime can
read the original session history, verify the contiguous source hash chain,
reconstruct the actual provider-native tool ID from retained original SSE
fragments, validate its advertised schema and existing `tool_called` /
`tool_result` hashes, and finish directly with the final answer. It never
reissues the first provider model request, rereads the source file, or
reexecutes the tool. Any previous final `model_request_sent` event, even one
without a valid response, permanently excludes resumption. A new user
message, altered source hash, revoked tool permission/read root, or changing
registered schema also denies it.

Cancellation is enforced at three separate points: before initial model
admission, before final model admission and during each streaming response.
The native route uses a strict wrapper so a thrown/unknown cancellation
callback is interpreted as a **cancel** while streaming. This is different
from the general production model watcher's historic permissive fallback.
No model request or tool execution may be authorized by an unavailable
control callback. The original provider/tool evidence is reconstructed and
compared with the model-facing assistant/tool messages before the second
request, preventing a caller from substituting a different tool result in
memory. All permissions, including the original Python read root, are
rechecked before disclosing the old result to a new model response.

Source tests include the actual two HTTP model-format POSTs through a fresh
private server, canonical native assistant/tool roles and provider IDs, one
registered calculator or real Python AST source read, independently hashed
original histories and fresh-process readback, failed final output, malformed
or incomplete SSE, context overflow **before** the second send, explicit
cancellation/revocation, no-duplicate execution, and safe resumption after
a pre-send interruption. A combined test run also exposed and repaired
mutable class-level fake-server request histories; test servers now retain
their own independently owned request/metadata lists rather than carrying
prior fixture state across cases. These tests do not measure real Qwen
accuracy, latency or actual native function generation.

The native first-response error/evidence object also retains any
**provider-reported** `prompt_tokens` and `completion_tokens` from the
original SSE usage frames, the first native function fragment's elapsed
seconds, and the complete original stream elapsed time. The original source
`model_response_received` event stores those fields alongside the exact
model-free preflight token count; it labels the server usage count as
reported, never as independently measured tokenizer truth. The default
JSON-action controller's fail-closed native tool rejection also retains the
same optional source usage/timing fields in its private failure event.
Missing/invalid backend usage remains unknown (`null`) rather than
inferred from character length or an invented count. The local test
server returns synthetic usage; these source tests cannot establish the
resident Qwen model's actual throughput or token overhead.

A separate NEW, source-pinned real resident-Qwen function probe was launched
as a centrally broker-admitted, registered one-use Thor job. Its independent
original `/slots` preflight observed the shared model busy. It therefore
**sent zero model requests** and executed zero tools; the process exited,
and its exact owner lease was independently released and verified absent.
This was not a retry of the earlier specifically denied model probe, which
remains unsent. The explicit no-send result is a limitation, not a negative
measurement of the model's native function-generation capability. No
resident service was stopped, restarted, or evicted.

## November 29 follow-on: durable ordinary conversation projection

The native proof originally retained its complete hash-linked model/tool
source events, but the ordinary `HistoryStore` conversation view contained
**zero** user/assistant messages after a successful native round-trip. The
separate `swaag history replay` command could verify event counts and hashes,
but a newly created SWAAG runtime could not show the completed native
exchange as a normal user turn. This was a genuine continuity gap, not a
provider-model or tokenizer failure.

The explicitly scoped native loopback helper now records the original user
text as an ordinary `message_added` source event immediately **before**
the first original model-request event. It still persists the complete
native original request prior to sending HTTP, and does not rewrite or
merge the user instruction into a tool result. After a fully verified final
native assistant response (including `finish_reason=stop` and `[DONE]`), it
records a second `message_added` event with the final assistant text and
metadata linking the original provider response, exact tool-result and
completed final model-response hashes. The assistant content is tagged
`untrusted_model_output`: it is not promoted to a system instruction or
local tool-execution authority. The original raw model/tool histories remain
available, complete and unchanged by ordinary history projection.

Standard SWAAG turn accounting is separate from message projection. The
source of a real accepted native turn now includes the existing
`turn_started` event after its original user message but before the first
model HTTP request, followed by exactly one `turn_finished` event after
its verified final assistant message. The latter records the original
assistant text, `tool_steps=1` and source response/result hashes. It does
**not** invent a normal JSON-action `BudgetReport`: the exact source-reported
model context and usage evidence remain attached to each of the two original
`model_request_sent`/`model_response_received` events. A newly started
SWAAG CLI/history reader now reports **one** reconstructed user-assistant
turn and one successful turn for a genuinely completed native round-trip,
not the previous zero counter. Incomplete/failed native provider requests
must not generate a `turn_finished` source event or an artificial success.
The source records from older revisions remain immutable and are **not**
retrospectively relabeled as accepted turns.

There are two narrow adjacent crash windows: the model response may already
have been durably accepted while the ordinary assistant message is not yet
saved, or that message may have been saved while the normal `turn_finished`
accounting event is still missing. A new **default-off, local-only**
`repair_verified_native_final_message_projection_once` helper addresses
only that case. It takes a fresh explicit projection authorization and
live cancellation callback, obtains the existing nonblocking session
execution lock and verifies the entire original event hash chain. It
requires the **latest** original event to be either the sole completed
native final model response with verified `[DONE]`, or its immediately
following single, source-linked final assistant `message_added`, exactly
two original model requests/responses, one actual read-only tool result,
one `turn_started`, and exactly one original user message. It refuses an
existing `turn_finished` or any newer user instruction. The saved final request must contain exact
`system`, `user`, `assistant` and `tool` messages with original provider
call ID and arguments; their bodies must match the independently
reconstructed first model/tool event sources. Current tool registry,
schema, configured permissions and read roots are independently checked
before the projection is exposed. It then appends only the missing
assistant message if absent, then one verified `turn_finished` event. If
the final assistant message already exists, it writes **only** the missing
turn accounting event; it performs **zero** model, tool, browser or other
external effects.

A duplicate projection, a changed user request, revoked scope, an
interrupted/incomplete final provider result, a missing source event hash,
an old model response superseded by a newer control message, or a prior
failed/unverified final model request all cause a no-effect refusal. A
fresh runtime must **never** interpret an uncertain provider outcome as a
completed final response, and the original read-only tool cannot execute
again during projection repair. Source tests simulate process crashes at
both the assistant-message write and the following turn-accounting write
after a real local two-POST completion
and independently validate that the finished original session can be
reconstructed without replay; alternate tests verify revocation and a
later user instruction prevent stale answer insertion. The repaired
history exposes one actual user/assistant pair in normal `HistoryStore`
state and retains the underlying source event hashes.

These tests continue to use the **local fake provider**, not the resident
Qwen model. This projection recovery is source-backed but not a new claim
of general cross-worker or production agent resumption. True resident
native function generation remains unverified after the distinct
broker-admitted probe observed a busy shared model slot and sent zero
model requests. The old denied probe has not been retried.

## November 29 actual backend tokenizer response compatibility correction

A separate read-only, broker-admitted metadata check reached the actual
resident Qwen Coder `llama.cpp` backend at its existing private endpoint,
without sending a single generation request. Its real `/props` and
`/apply-template` accepted the existing registered calculator native function
schema with `system` and `user` roles; `/tokenize` returned **only** the
`tokens` field, containing an array of **293** original integer token IDs
for that exact rendered test prompt. The model alias and chat-template hash
remained identical before and after counting. The original source response
and prompt are not committed; private read-only metadata receipt and safe
hashes are in the owner-only November 29 core project receipt.

Previously `_source_verified_budget` required an `n_tokens` integer; that
field is absent from the resident backend's actual successful tokenizer
response. The existing strict pre-inference code would reject every such
otherwise-valid real native tool request before the first model POST. Its
mock provider had returned `n_tokens`, hiding this compatibility defect.

The corrected model-free tokenizer preflight accepts either a positive,
bounded `n_tokens` count or the length of a nonempty array of verified
nonnegative integer token IDs. If both formats occur they **must agree**.
Boolean values, strings, out-of-range numbers, empty or oversized arrays,
missing fields and contradictory count/ID responses fail before the source
model-request event or any HTTP generation request. The exact backend token
count and the original request context cap remain authoritative, not
character-based estimates. No changes were made to the unchanged
loopback-only credential/origin restriction, default JSON-action path,
permissioned tools or no-replay behavior. The real shared Qwen backend was
**not** used to emit native tool calls in this metadata check; provider-native
function execution remains an independent, unverified acceptance milestone.

New deterministic localhost original-HTTP tests exercise both token-list-only
and matching dual-form responses through the complete permissioned source
path, plus contradictory, malformed and empty token-ID replies with zero
model requests. The focused native source and final-answer regression run
passed **59 tests**. This does not certify actual resident native-model
inference, throughput, or task accuracy; its material result is removal of a
previously deterministic preflight failure on the current real server.

A distinct local two-POST native conversation regression also exercises the
real backend's token-ID-array-only response format on **both** verified model
context budgets: original native function advertisement and source-linked
final assistant/tool-role response. It checks original role order, source
budget receipts, no extra tool authority, exactly two simulated HTTP model
posts and the actual registered calculator execution. The combined final
and initial native test modules passed 53 cases. This closes a second-request
coverage gap but remains a simulated generation transport; no claim of a
real provider-native response is made.
