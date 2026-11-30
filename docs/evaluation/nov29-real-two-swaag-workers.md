# SWAAG two model-driven workers: separately scoped source inspection

A separate, one-use SWAAG core-agent acceptance trial evaluates **real
WorkerManager** execution under a live model, not just the existing local
worker unit tests. The original is frozen against the clean canonical Git
source revision and contains two separate, read-only source-inspection tasks.
The permitted `python_source_structure` tool parses Python AST without
executing imports or source code. Neither worker can write files, use shell
commands, contact external accounts, or read the other's scoped source root.
Both workers have separate durable session databases and independent model
contexts. A fixed controller creates the two task assignments and aggregates
the results; **a language model does not select the child workers**. This
demonstration therefore does not, on its own, prove autonomous model-selected
multiworker delegation or native OpenAI function-call item serialization.

The two source fixtures are the original Git blobs of
`tests/test_delegated_tools.py` and
`tests/test_worker_revision_timestamp_collision.py`, copied into separate
one-file-only private worker roots. The immutable source oracle counts
**eleven** and **three** top-level test functions, respectively, with first
function names derived independently from Git. These facts are **not included
in the user requests to the two workers**. Both must use the registered AST
tool, then return a strict JSON object with the verified count and first
`test_*` name. The independent parent aggregation must be fourteen.

Reproduction entrypoints (owner-controlled, non-destructive, no automatic
replay):

`python -m scripts.demos.nov29_real_two_scoped_workers_once --repo "$CLEAN_GIT_REPO" --evidence "$NEW_PRIVATE_ORIGINAL" --prepare`

First verify the unchanged Git revision, exact source and runner/verifier
hashes, private original manifest/config, individual source-tool permissions,
actual resident model alias and prompt budgets. Obtain a new project-specific
broker lease on Thor and register the exact lease/model dependency in the
Raspi project exchange, verify the shared model inference slot is idle, and
only then explicitly opt into this single original model run:

`SWAAG_BROKERED_NATIVE_MODEL_URL="$REGISTERED_PRIVATE_QWEN_ROOT" SWAAG_REAL_TWO_SCOPED_WORKERS_ONEUSE=1 python -m scripts.demos.nov29_real_two_scoped_workers_once --repo "$CLEAN_GIT_REPO" --evidence "$NEW_PRIVATE_ORIGINAL" --run-once --lease "$ACTIVE_OWNER_BROKER_LEASE"`

The runner writes a durable one-use marker before any possible provider
request, sets model retries to zero, disables the completion evaluator, and
limits the controller to three action rounds and registered read-only source
parsing. It runs one WorkerManager task at a time to avoid competing for the
single shared model slot. It records each worker's actual status, session ID,
provider request/tool counts, original response and measured elapsed time;
its original must **never be rerun** after uncertain provider effects. If
worker A reaches a terminal `failed` or `canceled` state (not merely a thrown
exception), the driver preserves its original failure receipt and **does not
start worker B**. This avoids compounding a possibly sent, unverified first
model request with a second original model request. A separate local negative
test exercises this exact boundary with an injected uncertain first-provider
failure. The independent verification command reads actual original Git blobs
and worker histories but does not issue any new model request or execute any
tool:

`python -m scripts.demos.verify_nov29_real_two_scoped_workers_once --repo "$CLEAN_GIT_REPO" --evidence "$NEW_PRIVATE_ORIGINAL" --out "$NEW_PRIVATE_ORIGINAL/independent-verdict.json"`

A positive verdict requires two distinct completed worker sessions; exact
per-worker Git source hashes; hash-linked original event histories; real
model request/response event pairs; exactly one registered AST tool call and
one matching tool result **in each worker**; all file-read events confined to
its assigned source; strict JSON final answers matching the independent AST
facts; correct combined count; and durable worker records matching the
original results. Missing/forged responses, changed originals and any
cross-worker file access must fail. Model and tool event intervals and worker
wall durations are retained for measured comparisons. A local deterministic
provider test is solely evidence that the controller and verifier work; it
must never be called a real model demonstration.

All raw provider requests, exact leases, private original session histories
and worker IDs remain in the protected project evidence directory. A success
on the source task is one bounded example, not a statistical estimate of
long-term autonomous worker reliability. An actual provider-native
function-item check would be a separate trial. No existing E/F original or
previous unknown provider action may be replayed by this runner.

## Observed genuine Qwen original J and strict acceptance correction

**J was a real, unsuccessful source-frozen two-worker task, not an accepted
multi-worker result.** Its initial source revision was
`11bde066e730a160a2f8ad86f05a0f9600a1b4b9`, with one independently
addressed read-only `WorkerManager` worker assigned to each distinct source.
The real resident Qwen3-Coder model issued **seven structured-action model
requests per worker** and executed exactly **one registered AST source-read
tool per worker**, with correct SHA-verified Git source identities and
separate canonical history chains. The two worker durations were **130.499**
and **135.8 seconds**. Each generated **six rejected terminal actions**
whose terminal `assistant_message` was empty. The controller eventually
reported natural `completed` for each worker, but neither final text was the
strict JSON answer required by the original task. The independent source
verifier rejected the original with `Worker final answer was not strict JSON`.
The original one-use model/tool effects are consumed and may **never** be
replayed or retrospectively counted as successful.

J exposed a benchmark-controller acceptance gap, not a proof that the model
failed to access source: the source tool calls **were real and correctly
scoped**. The original runner stopped the second worker when the first was
terminal `failed`, but not when the first was natural `completed` with a
malformed answer. The corrected driver now performs a **read-only source
quality gate before starting the next worker**: it requires one actual
registered AST tool, correct source path and Git hash, actual file-read
receipts, complete matched model request/responses and a final
`assistant_message` that parses into exactly the requested JSON object and
matches the independent original Git fact oracle. Natural `completed` is
preserved as the worker's actual mechanical status, but it no longer implies
source-task acceptance. If the gate refuses, no further worker is launched.
The reason is recorded as a bounded, non-secret code alongside the original
worker receipt, without editing its source history or replaying its model.

The next distinct original has revised *task instructions* to clarify the
model's existing nested response protocol. The model must still produce the
outer SWAAG structured agent action; its terminal `assistant_message`
**must be a non-empty string containing only the requested JSON object**.
This change is a testable prompt correction, not an assertion that a new
original will pass. The source-bound tests exercise both a real local
`WorkerManager` that completed with a malformed answer (and **must** stop
before the second provider), and two distinct real local WorkerManager
sessions with registered AST calls and correct results (both pass the source
gate). Neither deterministic test is a substitute for a fresh real model
original with a new broker lease and protected one-use source.

The worker experiment uses SWAAG's **structured agent-action contract and
registered tool execution**, not a demonstration of arbitrary provider-native
function IDs or a model independently selecting a parent/child delegation
plan. Those native serialization capabilities and their limitations are
reported separately in the previous E/F source-bound demonstrations.

## Core runtime finding: bounded failure must not be worker success

The original J failure revealed a **second, independent core-agent defect**.
Once a model repeatedly violates the outer `agent_action` terminal schema,
`AgentRuntime` deliberately stops after its bounded validation-recovery limit
and writes a truthful assistant message explaining that the original task
was **not** completed. Previously that fallback used the same ordinary
`TurnResult` shape as a successful answer. `WorkerManager` therefore stored
`completed` even when the result said it had stopped without verified
completion. In J, that was the exact sequence for both original real Qwen
workers: each made seven model requests, used one genuine permitted AST source
tool, had six rejected terminal actions and ended with the explicit bounded
fallback instead of the required strict source JSON.

The corrected core runtime now attaches an optional machine-readable
`termination_reason` to `TurnResult` for **six explicitly fail-closed stop
paths**: exhausted action budget, repeated invalid agent-action output,
repeated tool discovery, denied exact requested filesystem path, identical
failed tool invocations and exhausted completion-verification rejection.
It leaves the original assistant message and required append-only
`turn_finished` fields unchanged. For a new bounded stop, the event also
records `status=failed` and the exact `termination_reason`. Rebuilding the
canonical journal now counts that outcome as a failed turn instead of a
successful one; normal success and old event payloads retain their prior
shape and interpretation. Historical original events are never rewritten.
The worker manager checks that reason before accepting terminal success. Under its existing owner-control
transition lock, it persists a `worker_failed` record with the bounded reason
and the actual assistant fallback text, or reconciles a newly delivered owner
control. A natural successful answer still reaches `completed`; the
mechanical status and the independently verified user-task answer are
separate facts.

The source-level acceptance tests run the actual local `AgentRuntime` model
validation and `WorkerManager` lifecycle through a deterministic first-party
test client that repeatedly returns an invalid terminal answer. They verify
that the runtime reports `validation_recovery_exhausted`, the worker ends
`failed` rather than `completed`, the failure reason survives a new worker
manager instance and the real history contains one original `turn_finished`
without duplicate models or tools. A separate normal worker remains
completed and untagged. This is **controller regression evidence**, not
proof of a new accepted live Qwen task. The next distinct source-frozen
original is necessary to evaluate actual model behavior after the correction.

Historical J cannot be restarted or overwritten to relabel its failure.
Prior clean source revisions and owner-approved original trial manifests
remain immutable for supervisor evaluation.

## November 30 distinct split-responsibility experiment

The spent J original repeatedly returned a structurally valid combined action
with no tool calls, `continue_loop=false`, `silent_completion=false`, and an
empty `assistant_message`. Each rejection was legitimate: it did not prove
that the final source facts had been returned. The portable schema deliberately
excludes `minLength` and conditional keywords; adding unqualified schema
features is not an established cross-provider solution. The new explicit
`--scenario split` experiment instead uses the existing one-semantic-
responsibility runtime: a concrete tool decision, a later model tool decision
with no remaining calls, and a separate terminal-response contract. It retains
one permitted read-only AST tool per independently scoped worker and fixed,
new Git inputs `tests/test_native_tool_protocol.py` and
`tests/test_worker_uncertain_model_resume.py`. Their independent top-level
counts are ten and eight. No answer facts are embedded in the objectives.

Preparation, live one-use launch, and independent verification use the same
commands above with `--scenario split`, a new evidence directory, a clean
source-pinned revision, and a matching isolated installed package. Existing
legacy originals must not be replayed or retroactively modified. The split
runner binds a process-local admission check to the real first-party model
client before every generation POST, after its independently bounded idle
wait. The check revalidates the exact live Raspi lease, owner dependency and
resident model idle slot, and records each admission in a private one-use
receipt before sending. A refused or unreadable authority becomes a durable
known no-send failure; it is not a retryable unknown inference effect. The
check does not make an idle observation exclusive or prevent other clients
racing into the shared slot.

The independent verifier now reparses original Git blobs rather than trusting
manifest-declared counts, checks the exact original file-read text and order,
correlates unique model request and response IDs, and verifies the final raw
model response against the durable terminal answer. It opens only a closed
worker database in immutable read-only mode, without schema migrations. The
split live verdict additionally requires a matching per-generation admission
receipt for every model request. Deterministic local tests may explicitly mark
fixture-only verification; such a result is not live provider acceptance. No
production setting or default action contract is changed by this experiment.

### Observed November 30 split original L and controller correction

A fresh split-responsibility original at published revision `4ae4967` was
actually run on the resident Qwen3-Coder service after a separate broker
reservation. Worker A used the registered AST source reader exactly once;
its exact permitted source and independently computed ten-test count were
verified against the original Git blob. All seven model request/response
pairs and seven per-dispatch admission receipts correlated. Each request had
an exact, fitting token budget. The model declined further tools but returned
an empty terminal `assistant_message` three times. The three terminal
responses ended normally rather than exhausting their output allowances.
The worker incorrectly committed the internal empty-tool-selection
placeholder as a completed result. The independent source gate refused that
answer, and worker B was never started. Worker A took 88.517 seconds. This
is a genuine failed model/controller trial, not proof of successful split
responsibility or native provider-function execution. Retain L and its
original histories unchanged; never replay or retroactively relabel it.

The reproduced controller defect is corrected separately from model quality:
an empty concrete tool selection now returns `None`, just as a declined
capability selection does. Only a concrete tool action or a fully validated
terminal response can become the selected action; rejected intermediate
results cannot survive the validation loop as completion. Bounded exhaustion
now reaches the explicit failed-turn/failed-worker mechanism already
introduced for combined actions. Split decision budgets are also retained
in the turn's budget report list, matching combined-action reporting; the
complete per-request journal remains authoritative for any additional
semantic subcalls. Regression reproduces the observed response shape using
an actual scoped AST tool, verifies failure after repeated invalid terminal
responses, and separately verifies recovery when a later terminal model
response is valid. The unchanged production contract still requires nonempty
terminal text and portable schema-constrained decoding. Whether a different
model-facing answer contract improves the actual resident model's terminal
response remains an open measured question; do not infer it from these
local controller tests.

An offline follow-up used the installed llama.cpp grammar validator and the
local source converter at revision `86b94708`. Its grammar accepted the
current portable empty string as well as nonempty text and an escaped JSON
object. A candidate `minLength: 1` on the terminal message rejected the
empty string, while still accepting whitespace-only text and escaped JSON.
The validator's exit code alone was not a validity verdict. The current
SWAAG portable-schema guard correctly rejects this extension; no provider
request was sent and no schema policy was relaxed. This is a candidate for
explicitly qualified provider-specific research, not a deployed solution to
the model's missing answer content.
