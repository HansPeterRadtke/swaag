# Strict broker-admitted Qwen-native function selection: separate, one-use acceptance

The **ordinary SWAAG controller remains the existing JSON-schema action agent**.
The existing `execute_native_readonly_loopback_once` and its round-trip and
recovery functions remain numeric localhost-only. They do not gain shared-host
permission by changing their caller's configuration, inventing tool IDs or
setting a regular model flag.

A new **explicitly opt-in** experimental adapter in
`src/swaag/native_broker_agent.py` supports exactly the present resident Thor
Qwen Coder alias on a configured numeric private endpoint. The operator must
supply the actual private URL in the process-local
`SWAAG_BROKERED_NATIVE_MODEL_URL` environment setting; no real private
address is tracked or printed in the public source or this document.
The one-use source is `scripts/demos/nov29_native_broker_original_oneuse.py`;
the independent, read-only source/hash/event oracle is
`scripts/demos/verify_nov29_native_broker_original_oneuse.py`.
This is a **different original user request** from previous denied or busy-slot
probes and from the November 28 / 29 JSON-action read-only demonstrations.
It must never replay one of their model requests or replace prior verdicts.

## Authority and transport

Before either model HTTP request, the adapter independently queries the
existing trusted Raspi resource broker over strict-host-key, batch-mode SSH.
The **Raspi owner-project exchange is separately checked before either model
POST**, requiring this exact enrolled SWAAG project to report active, with
one matching Thor Coder model service, `temporary_project` classification,
`resume_required=false` and the **same exact active lease ID in its declared
purpose**. A broker reservation is not project registration; absent,
refused, stale, mismatched or forged exchange metadata fails **before** any
model request. This additional preflight does not automatically publish a
resource claim or replace the project's obligation to register and then
release the shared model dependency in Raspi.
It requires the exact currently active unexpired lease ID owned by
`owner-20261128-swaag-core`, enough real expiry headroom for the configured
hard model-generation deadline, a first-party `LlamaCppClient`, the exact
resident Qwen model identity and a current idle verified `/slots` sample.
An idle slot is **advisory, not an exclusive backend reservation**; if another
consumer enters after inspection, the result is uncertain and is never
claimed as exclusive or silently retried. Any missing, refused, queued,
wrong-owner, expired or malformed broker record, unverified slot, changed
model, revoked permission or unavailable cancellation callback fails closed.
These checks do not stop or evict other consumers, alter their model or
change the resource broker.

The first-party streaming client adds a separate
`private_broker_admitted_only` transport option. The default behavior and
existing private-loopback-only contract remain intact. The separate direct
transport accepts only numeric private nonlink-local HTTP destinations;
**the higher-level adapter further pins the exact owner Qwen endpoint**.
There is no HTTP proxy, environment routing, bearer credential or redirect.
For every original provider SSE stream, SWAAG validates terminal `finish_reason`
and `[DONE]`, real provider tool ID, original bounded JSON argument fragments,
exact registered function name and schema, immutable model-request event,
permissioned execution result, and original source event hash chain.
The model-free `/props`, `/apply-template`, `/tokenize` sequence checks actual
native role and function rendering and exact server token count **before**
each generation request. The second request carries genuine OpenAI-compatible
`system`, `user`, `assistant.tool_calls`, and matching `tool.tool_call_id`
messages and offers no further callable tools.

The sole permitted original tool for this acceptance is SWAAG's registered
pure `calculator`, with both stateful and side-effect tools disabled. The
frozen user asks for the actual registered result of `17 + 25` (expected 42).
This is not a general internet, browser, filesystem-write or shell agent
permission. The permit does not grant future sessions or arbitrary models
access. The first real model request is durably saved before sending; the
real tool result cannot be repeated across interrupted or new processes.
If second model admission fails **after a real original tool completed**,
the first model and tool are not replayed; the existing source history stays
available for separately reviewed recovery. The shared broker adapter does
not yet independently implement such resumed final inference.

## Frozen run and independent acceptance

A new clean detached source checkout is needed on Thor, separate from the
protected November 29 source worktree still awaiting independent review.
Do not alter or remove that earlier checkout. Use its own new isolated Python
runtime with SQLite >= 3.51.3 and the existing package dependencies. Prepare
and run as *separate* steps in a freshly named owner-private evidence folder:

```sh
SWAAG_BROKERED_NATIVE_MODEL_URL="$EXISTING_PRIVATE_MODEL_ENDPOINT" \
python -m scripts.demos.nov29_native_broker_original_oneuse \
  --repo "$NEW_CLEAN_SOURCE" --evidence "$NEW_PRIVATE_EVIDENCE" --prepare
SWAAG_BROKERED_NATIVE_MODEL_URL="$EXISTING_PRIVATE_MODEL_ENDPOINT" \
SWAAG_NOV29_BROKERED_NATIVE_ONEUSE=1 python -m scripts.demos.nov29_native_broker_original_oneuse \
  --repo "$NEW_CLEAN_SOURCE" --evidence "$NEW_PRIVATE_EVIDENCE" --run \
  --lease-id "$ACTUAL_VERIFIED_OWNER_THOR_BROKER_LEASE"
python -m scripts.demos.verify_nov29_native_broker_original_oneuse \
  --repo "$NEW_CLEAN_SOURCE" --evidence "$NEW_PRIVATE_EVIDENCE" \
  --out "$NEW_PRIVATE_EVIDENCE/independent-verdict.json"
```

The verifier independently loads frozen original Git blobs and source hashes,
the advertised function schema, exact original user text, real provider model
request and stream fragments, model-issued tool call ID, original tool
invocation/answer, matched native final messages, exact budget receipts,
terminal final response and all durable event hashes. It also reports source
latency/token receipts, and refuses ambiguous or replayed evidence. Only an
actual complete, independently accepted outcome qualifies as genuine native
provider function calling. A passing synthetic/loopback test or a run that
exits zero without accepted source evidence does not qualify.

All original requests and private model/event logs remain in the owner-only
`/data/var/swaag-benchmarks/owner-20261128-swaag-core` receipts on the host.
Only non-sensitive source code, tests and accurate aggregate results go into
Git. Keep original user instructions, other workers, third-party model
consumers and the prior accepted/rejected demonstrations untouched. No voice,
Android, ASR/TTS, website, publication or account changes belong to this run.

## Model-free source acceptance

Tests use a fresh private localhost fake-provider HTTP/SSE server for the
*generation* stage and actual SWAAG registered tool and HistoryStore, plus
separate strict broker admission tests for active/denied/wrong-owner/expired
leases, single idle-slot requirement, cancellation, no-proxy direct private
transport, exact roles, source event IDs and no-replay. These tests do not
contact Qwen or prove a live model's actual native function emission. The
previous one-use real Qwen attempts remain historically separate.

## Observed real Qwen provider-native function exchange — original retained

The first separately frozen owner-original source revision
`75a3068f3a9dc6825892809d69e0920c0f74c474` was actually executed once on
the existing resident Thor Qwen Coder model. Its original private process
configuration, real model and tool requests, original source file hashes,
model-provided call ID, strict native assistant/tool-role conversation,
registered calculator result, journal and independent verdict are retained in
`/data/var/swaag-benchmarks/owner-20261128-swaag-core/receipt-CALTASK_610127a45385d1c5ed11/real-native-broker-new-original`.
The actual *original* provider function was `calculator`, with expression
`17 + 25`. SWAAG executed exactly one registered pure tool, returned **42**,
and the real Qwen final answer used its **original provider-issued function
ID** and matching `assistant.tool_calls` and `tool.tool_call_id`. This is not
merely an ordinary assistant/user serialization or SWAAG JSON-schema action.

The real model returned two completed native-chat responses in **10.037
seconds end to end**. The model-free native prompt/tokenizer checks reported
**349** input tokens for the initial function-call request and **141** for the
follow-up assistant/tool message request; the backend additionally reported
**27** and **21** generated tokens respectively. These are per-request
measurements from the original provider, not a generic agent throughput
benchmark. The accepted second response's model wall time was **2.2634
seconds**. The immutable source journal holds exactly **12** original events,
including two model requests, two accepted model responses, one registered
tool invocation/result, one original user message, one completed assistant
message and one finished turn.

The independently run original Git/source/model/tool/event-hash verifier
returned **`verified_first_pass`, fourteen of fourteen checks passed**.
A separate fresh SWAAG CLI process recovered **one** user/assistant turn and
**two** ordinary messages from this original journal without contacting the
model or repeating the tool. The original journal hash was independently
checked unchanged. No original prior denied probe was replayed. The model
lease was released only after the owned process exited, and the shared model
was not restarted or evicted.

These facts establish **one actual original real provider-native function
round trip** with bounded permitted tool authority and durable history. They
do not establish all-tool autonomy, consistent reasoning across many tasks,
voice/Android deployment, arbitrary model interchangeability, or recovery
from a *real* interrupted provider transaction. Distinct source tests for
broker-native resumption and local final-message projection after a simulated
crash must be kept separate from the accepted original real-model outcome.

## Follow-on source-only recovery and endpoint-hygiene correction

After publishing the accepted original source revision, the separate private
adapter gained two specifically bounded recovery paths. A fresh current
resource lease and independently verified idle model slot may authorize
*only the remaining final answer*, but **only if** the original provider tool
call and result exist in an untouched source chain and **no** prior final
model POST was recorded. If an uncertain final POST already occurred,
resumption is permanently rejected; the original tool is never executed
again. A separate purely local, no-broker-lease-required source projection
may repair a verified **completed and committed** final model response if an
interruption happened before the ordinary assistant message/turn receipt was
saved. Both cases have actual local HTTP/SSE and durable-event source tests,
but not a newly interrupted real Qwen call.

The first published experimental source revision inadvertently contained the
private numeric overlay endpoint as a literal in source. It was *not* an
account credential or bearer token, but storing network topology in public
source conflicted with the project rules. The corrected current source
requires the actual numeric private address solely in a process-local
`SWAAG_BROKERED_NATIVE_MODEL_URL` variable and a private test configuration;
no default address, hostname inference or automatic fallback is permitted.
The exact literal is absent from the current source and documentation.
**Git history still contains the earlier original revision**, which must not
be rewritten, force-pushed or concealed without separately authorized
preservation/rotation review. The original source-bound model evidence still
points to that immutable historical revision; it must not be relabeled as a
run of the corrected version.

## November 29 shared-model exchange registration safety guard

After the original two separately verified live native Qwen trials, source
inspection revealed that checking only the resource-broker reservation could
admit a model request without a matching current project-exchange dependency.
The published experimental adapter now requires both distinct control-plane
sources on **each** native provider POST, before any inference. Exactly one
active owner project report must include its exact pinned shared model and
active lease ID; wrong-owner, missing model, stale project, incorrect lease,
wrong criticality, refused or malformed exchange status are all rejected
without contacting the model. Independently simulated unit tests verify
these negative paths and retain the original no-replay bound. This change is
source-tested and **not** attributed retrospectively to either earlier
original real-provider trial. Both earlier actual calls were externally
registered correctly by the project worker and their original histories
remain unchanged.
