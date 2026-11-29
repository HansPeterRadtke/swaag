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
