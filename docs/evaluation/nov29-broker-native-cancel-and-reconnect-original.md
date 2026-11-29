# Source-pinned native function cancellation after real tool result; separate-process recovery

This is a **new**, independently identifiable, broker-admitted resident-Qwen
source task, not a replay of either completed November 29 provider-native
calculator or AST inspection original. The newly frozen user request asks the
registered **pure calculator** to compute `(9 * 7) - 2` (expected **61**).
The model's actual assistant native `tool_calls`, its provider-issued function
ID, original raw argument JSON, real registered pure tool output, and complete
append-only SWAAG session history must be preserved and source-verifiable.
No filesystem write, shell, browser, external-account, stateful or side-effect
tool is granted. The user instruction is fixed; the model may not be
requeried when an original effect's status is uncertain.

Unlike the earlier single-process test, this original task deliberately
cancels **after the first real native model tool response and completed
registered calculator `tool_result`, but BEFORE sending the first final-model
request**. The first process is then required to exit. A different OS process
must use a **different newly registered owner resource-broker lease** to
reconstruct the accepted original native assistant/tool messages from durable
source history and send *only the still-unsent final model request*. A final
request ever recorded as sent or uncertain is not eligible for another POST.
The adapter verifies the actual currently active Raspi broker reservation and
the matching current Raspi owner-project exchange model dependency before
**each** permitted model request, and independently requires a presently idle
verified single Qwen inference slot. An idle observation is not exclusive
backend ownership. Original model/tool events are never fabricated, queued for
implicit retries, or taken from a previous canceled run.

The source is
`scripts/demos/nov29_broker_native_cancel_resume_oneuse.py`, with an
**independent** Git/source/blob/native tool ID/session verifier at
`scripts/demos/verify_nov29_broker_native_cancel_resume_oneuse.py`.
The separate immutable `prepare` step writes the exact original clean Git
revision and SHA-256 source blobs, user request, read-only tool schema,
explicit private model configuration, two-stage no-replay permissions, and
initial manifest. Preparing performs **zero** model requests. The task and
verifier source files themselves are included in the original Git blob
fingerprint. The owner-specific model endpoint is supplied ONLY through
process-local `SWAAG_BROKERED_NATIVE_MODEL_URL` as an explicit numeric private
address, not committed or inferred through DNS or the public repository.

## Three distinct controlled stages

Run from a **new** clean detached source worktree with a correctly installed
isolated SWAAG Python runtime (including SQLite >= 3.51.3), and a new private
evidence directory not present before `--prepare`. The earlier two accepted
real native trials and their frozen worktrees must remain unchanged.

```
# A: source-only freeze; no model use and no broker lease required.
SWAAG_BROKERED_NATIVE_MODEL_URL="$LOCAL_PRIVATE_QWEN_URL" \
python -m scripts.demos.nov29_broker_native_cancel_resume_oneuse \
  --repo "$PINNED_NEW_SOURCE" --evidence "$FRESH_PRIVATE_EVIDENCE" --prepare

# B: separately broker-admit and register the FIRST exact owner model lease;
# verify the only inference slot is idle before this single original effect.
SWAAG_BROKERED_NATIVE_MODEL_URL="$LOCAL_PRIVATE_QWEN_URL" \
SWAAG_NOV29_NATIVE_CANCEL_ORIGINAL_ONCE=1 \
python -m scripts.demos.nov29_broker_native_cancel_resume_oneuse \
  --repo "$PINNED_NEW_SOURCE" --evidence "$FRESH_PRIVATE_EVIDENCE" --first \
  --lease-id "$FIRST_ACTIVE_OWNER_BROKER_LEASE"

# The first process must exit; recheck original source and model effects,
# then RELEASE only its completed lease. Never repeat stage B.

# C: separately broker-admit/register a NEW lease and recheck shared slot.
# This MUST run in a NEW OS process, under a distinct lease identifier.
SWAAG_BROKERED_NATIVE_MODEL_URL="$LOCAL_PRIVATE_QWEN_URL" \
SWAAG_NOV29_NATIVE_RESUME_FINAL_ONLY_ONCE=1 \
python -m scripts.demos.nov29_broker_native_cancel_resume_oneuse \
  --repo "$PINNED_NEW_SOURCE" --evidence "$FRESH_PRIVATE_EVIDENCE" --resume \
  --lease-id "$NEW_ACTIVE_OWNER_BROKER_LEASE"

# After this process exits, release only its second lease, then independently
# inspect the immutable original, with NO model calls or tool execution.
SWAAG_BROKERED_NATIVE_MODEL_URL="$LOCAL_PRIVATE_QWEN_URL" \
python -m scripts.demos.verify_nov29_broker_native_cancel_resume_oneuse \
  --repo "$PINNED_NEW_SOURCE" --evidence "$FRESH_PRIVATE_EVIDENCE" \
  --out "$FRESH_PRIVATE_EVIDENCE/independent-verdict.json"
```

## Read-only CLI check before any live resume

A published `swaag history native-resume-status <SESSION>` subcommand now
inspects a native original journal without opening a model HTTP connection,
executing a tool or changing the original history. It independently validates
session sequence and hash links, the unique original model request and
accepted provider-native function stream, matching exact registered tool
schema and current read-only permission, exactly one completed registered
tool call/result, and a `tool_result` as the latest event. It returns
`source_eligible_requires_fresh_admission` only when the original final
provider POST is unambiguously **absent**. Any already sent or uncertain final
request, revoked permission, added user instruction, missing source or malformed
journal returns `not_eligible` and a nonzero command exit status. Output
contains bounded reason and source hashes, **not** the raw model/user message,
provider ID or file contents.

```
python -m swaag --config "$FRESH_PRIVATE_EVIDENCE/config.toml"   history native-resume-status swaag-native-original-pre-final-cancel-fresh-20261129
```

This read-only diagnosis is **not** a model-admission token. A new final request
still requires a separate explicit owner opt-in, a different active Raspi
broker lease and matching current owner project exchange service dependency,
verified current idle inference slot, original-process exit and the full
source/hash/authority checks in the real `--resume` path. Local HTTP tests
verify read-only eligible/blocked states before and after a completed final,
a formerly uncertain sent final and a revoked tool permission. A real
interrupted Qwen source trial remains separately required.

The first process records `first-started.json` BEFORE any model send and
`first-result.json` AFTER cancellation, with its own PID, exact original
lease ID and final verified `tool_result` hash. The existing runtime
cancellation callback is set to **False** throughout the real first provider
stream and real tool execution. It becomes **True** only after the complete
registered tool_result is stored in HistoryStore. The normal brokered adapter
must then refuse to advance to the final model POST. A first-stage exit code
of zero **alone** is not acceptance: an independent event readback must find
exactly one model request, one model response, one tool call/result, no
`model_call_failed`, no final request, and the `tool_result` as latest durable
event. An unexpected final send or tool failure fails the experiment.

Before a fresh resume, SWAAG requires the original process PID to be absent,
**different first/resume lease identities**, an intact matching original Git
source/task/config manifest, no prior `resume-started.json`, and the exact
original source-chain hash and event counts. The newly authorized model
request is durably written BEFORE its provider POST. Missing or uncertain
original evidence, revived prior PID, stale lease, changed user authority,
revoked tool permissions or cancellation aborts the resume without retry.
Even when the source was accepted but a subsequent resume model POST fails,
its marker remains consumed; no implicit regeneration or later replay may
replace it. The actual `tool_result` is not re-executed by the resume path.

The independent verifier reopens all frozen source Git blobs, both one-use
markers and source-linked phase receipts, the original model-generated native
function ID and expression AST, actual registered calculator result 61, exact
initial/final model roles and input budgets, provider-generated assistant/tool
call-ID correlation, complete original event hash chain, cancellation point,
completion stream marker, accurate final answer, two genuinely different
process PIDs/leases, and the total absence of duplicate tools, model retries,
errors or unauthorized effects. It returns `verified_first_pass` only if **all
fourteen evidence checks** pass. A failed verification is retained verbatim;
never rewrite an original ledger to make a negative result disappear.

## Model-free boundary tests and remaining scope

The source-only tests use a fresh local HTTP/SSE source fixture with the real
first-party SWAAG client, registered calculator and durable event store. They
cover the complete first/cancel/separate-fake-worker/resume/final chain,
uncertain sent-final no-replay, original source-tampering rejection, dirty Git
refusal, prior process still running, identical-lease denial and explicit
opt-in failure. A simulated second-worker PID is **only** used in the local
fixture; the real harness always checks genuine process PIDs and two distinct
OS processes. Passing this fixture is not real Qwen recovery acceptance.

This single experiment, if completed against the genuine resident Qwen model,
would prove **one bounded interruption-and-reconnection path** where the
interruption occurs **before** a final provider POST. It does not demonstrate
recovery from an already-sent uncertain request (which must remain blocked),
multi-worker delegation, general multi-tool autonomy, frequent-interruption
reliability, or arbitrary online tools. The normal production JSON-action CLI
and Voice Assistant remain unchanged. All exact provider receipts and task
histories remain private under the enrolled project's owner receipt on Thor.

## Genuine resident-Qwen cancellation and fresh-process recovery result

The new original task was frozen to exact Git revision
`2a3e52f261f75c3aa4c538500a2bff6c50f92290` and prepared in an isolated
clean Thor worktree and compatible Python/SQLite environment. Its original
source, first-party tool schema, model profile, fixed user request, read-only
permissions, manifest and original Git blob hashes are retained privately
under this SWAAG owner receipt:
`/data/var/swaag-benchmarks/owner-20261128-swaag-core/receipt-CALTASK_24f185666f81f12d3df7/real-native-cancel-resume-original`.
This is **not** a replay of the earlier calculator task or an AST scenario.

The first genuine resident Qwen provider-native request offered only the
registered pure calculator. The model selected `(9 * 7) - 2`, SWAAG executed
it once, recorded the real provider-issued native function ID and the
correct original tool result **61**, and the explicit live cancellation
callback became true immediately after that result's source event committed.
The brokered continuation then **refused before issuing a final model HTTP
POST**, leaving exactly one model request/response, one actual registered tool
call/result, no failure, no retry, no completed final turn and the `tool_result`
as the last original event. The first separate OS process exited zero after
**10.627 seconds**. Its first active owner model lease was independently
released and its shared-model dependency removed before beginning the next
phase. A fresh audit verified the original result/source hash, that first PID
had exited, and that the original final model request had never been sent.

A **different actual OS process** used a **different** newly admitted Raspi
resource-broker lease, a fresh active owner-project model/lease registration,
and a freshly observed idle Qwen slot. It reopened the exact original
hash-linked provider tool call and previously saved calculator result from
the same immutable SWAAG session, constructed the correct `assistant.tool_calls`
plus matching `role=tool` input, and sent **only the still-unsent native final
model request**. No original tool or initial provider request was replayed.
The final result was source-linked and accurate, with an accepted finished
assistant turn. The resumed process exited zero in **9.294 seconds** and its
separate second model lease was independently released afterward.

The real model-free context budgets reported **385 exact input tokens** for
the initial native-function request and **183** for the final assistant/tool
request, both well inside the configured model window. The provider reported
**30** and **21** generated completion tokens for the two model calls. The
append-only original session contains exactly **twelve** event records with
two genuine model requests/responses, one tool invocation/result, no repeated
or failed model effects, one user message, one assistant answer, and one
finished turn. These figures are actual one-off measured receipts, not a
controlled task-speed comparison or statistically representative reliability
estimate.

The separately run Git-source/original-native-model-call-ID, source-event,
permission, calculation, explicit cancellation, separate-process/lease,
role-matching, exact-context-budget and final-response verifier returned
**`verified_first_pass`, fourteen of fourteen checks passed**. A further new
SWAAG CLI process independently reconstructed **one** complete original
conversation turn and **two** ordinary messages from the persisted session,
without model access or re-executing a tool. An altered copy of the original
calculator tool result was detected as invalid, and the original journal
remained byte-for-byte unchanged. The new read-only CLI
`history native-resume-status` correctly returned **not eligible** on the
completed real session, because its final model request had now been sent;
that check created no provider request or tool effect. The exact private
original timing/usage source index is retained as
`measured-real-qwen-native-cancel-reconnect.json` in the same owner receipt.

This establishes **one genuine controlled cancellation after an accepted
provider-native tool result, followed by successful final-only recovery in a
second process under a new lease**. It does **not** establish recovery from
an already-sent and genuinely uncertain provider request: such requests are
still explicitly refused. It does not demonstrate multiple native tool calls
within a single uninterrupted task, multi-worker delegation, broad autonomous
reliability, or voice/Android deployment. It is an experimental, default-off
source-backed developer capability that leaves the normal SWAAG JSON-action
agent unchanged. The manager/supervisor has not yet independently reviewed
this current work receipt; the worker's external-original verifier is distinct
from that pending organizational acceptance.

## Distinct already-sent and unknown native-stream boundary

An additional first-party local HTTP/SSE source test cancels the first native
provider function stream **before** a complete original provider tool call
can be accepted. SWAAG records one source model request and one durable
`model_call_failed` with `provider_effect_uncertain=true` and
`automatic_retry_suppressed=true`; it executes **zero** registered tools,
records no model response and creates no valid final-only recovery source.
The new read-only `native-resume-status` inspector reports `not_eligible`,
and a fresh final-only resume attempt is refused without another provider
request. This failure is a deliberately separate **simulated** HTTP boundary
check. It is not a claim that an actual ambiguous resident Qwen request was
recovered; that form of retry remains prohibited.
