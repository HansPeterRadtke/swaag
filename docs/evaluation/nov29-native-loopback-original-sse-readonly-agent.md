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
native helper is not activated in the ordinary production CLI, does not
send a follow-up model request after producing the verified tool-result
messages, and does not by itself provide native model delegation or general
autonomous computer reliability. The original denied real native-model
probe remains unsent and must not be replayed. A future real provider-native
run requires a **new** approved, resource-broker-admitted task and independent
permission, model-origin and source/round-trip acceptance evidence.
