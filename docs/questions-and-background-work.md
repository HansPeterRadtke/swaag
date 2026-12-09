# Durable questions and authorized background work

Unresolved questions are a projection of canonical session history. The question ID is the original `agent_question` event ID; criticality, reason, provisional assumption, and source sequence are retained exactly. User messages do not silently resolve questions. Legacy checkpoints without question state are rebuilt from history on first load.

The `questions` capability lists unresolved questions or records an explicit resolution: `answered_by_user`, `answered_by_research`, `superseded`, `irrelevant`, or `expired`. Every resolution cites existing history event sequences and includes a reason. User answers require a user-message source; research answers require recorded tool/source evidence. These are provenance checks: the model still decides whether the evidence actually answers the question. Assumptions remain provisional. Resolved questions leave active state, while their original event and complete resolution remain in exact history. Worker/AG-UI streams expose question and resolution events, including a stable question ID.

Unresolved state is included in normal action context. Full content is used when it fits; measured overflow can use the existing semantic projection/recovery path. The `questions.list` locator recovers exact current state. When that capability is disabled, the source cannot be projected through an unavailable recovery tool. `runtime.max_open_questions` defaults to 128 entries; `runtime.max_open_question_chars` defaults to 65,536 combined question/reason/assumption characters. Both are positive configurable limits. Capacity pressure rejects new questions without deleting existing questions or preventing useful actions and resolution calls.

Background work uses existing orchestration plans and workers. It does not invent tasks or authorization. Create a complete unstarted plan, then use `background_work.enqueue` with the plan ID and the exact history sequence of the authorizing user message. The tool binds the source to its current session. The transport API is `orchestration.backlog.enqueue`, with `plan_id`, `authorization_session_id`, and `authorization_event_sequence`; inspection/cancellation use `orchestration.backlog.list` and `orchestration.backlog.cancel`. The control endpoint retains the service's existing local trust boundary.

The enqueue transaction stores the authorization event hash and reviewed plan revision. Missing sources, non-user sources, invalid/empty plans, bound workers, and queue overflow fail closed. Interpreting the user's scope remains a model responsibility: citing any user message does not make unrelated work authorized. A later plan revision holds the entry until the current plan is reviewed and explicitly queued again. Exact enqueue retries are idempotent.

Before a background dispatch is committed, the dispatcher reacquires the
canonical source's existing control lock and verifies the exact original
nonempty user message, sequence, session and hash, the current plan
revision and unbound draft, and the separately recorded enqueue event.
A missing, corrupt or replaced source or inconsistent enqueue receipt
holds the original pending entry without a dispatch. An ordinary valid
append or verified archive of that same source does not revoke it.
Exact enqueue retries also require the original hash and receipt.
A lost or replaced backlog row cannot turn a recorded backlog plan
into an ordinary immediate start. Verified cancellation of an unstarted
queue entry still permits a separate explicit immediate start.

A committed background dispatch is a spent queue receipt, not proof of
successful work. The original authority and the recorded enqueue/dispatch
events are checked again by ordinary worker admission, including restart
recovery and successor starts. If they cannot be verified, the receipt
moves to `dispatch_blocked`, preserving its original identity and recording
one refusal. It remains visible in backlog inspection but cannot be queued
again or canceled as an unstarted queue entry. Existing workers are not
automatically canceled, and no new worker start is permitted; ordinary
plan cancellation is still available. A valid claim may be followed by
a refusal at worker admission, so the returned plan identity is not proof
of a started worker. These are cooperating canonical-source and durable
receipt checks, not a transaction spanning every filesystem, provider or
worker process, a cryptographic defense against arbitrary replacement of
all state, or an assessment of semantic user intent. The current policy
for explicitly authorized changes to already running plans is unchanged.


`communication.idle_work_mode` has three explicit behaviors and defaults to `finish_only`. In `finish_only`, queued work persists but nothing starts automatically after foreground work ends. `authorized_backlog` dispatches only plans already authorized by a recorded user message. `autonomous_continue` is the stronger explicit keep-working mode from the recordings: it first drains any authorized backlog, then, only while the system is otherwise idle, may ask the orchestrator model for one additional history-grounded useful task. The model may decline. Generated work must be grounded in durable conversation/history, known projects, unresolved questions, or demonstrated goals; must respect explicit stop/pause and project boundaries; and is never represented as a user-authored request. High-impact/destructive, purchase/financial, publication, messaging, security-sensitive, or similarly consequential work requires clear autonomous authorization evidence rather than merely being a plausible idea.

The dispatcher defers while any plan is active, any worker is queued/working/canceling/waiting for input, a communication request is queued/processing, or a direct runtime turn has an active marker. Authorized backlog work always precedes generated work. Autonomous generation creates at most one ordinary durable orchestration plan at a time, records an `autonomous_work_generated` event containing its objective, worker objective, and rationale, and then uses the existing worker/model scheduler. `communication.autonomous_idea_interval_seconds` defaults to 300 seconds and prevents repeated idle model calls when no useful task is found. A newly active plan itself suppresses further autonomous generation until it stops being foreground work.

`communication.max_background_plans` defaults to 128 pending/held user-authorized plans. It is a positive count. Overflow rejects additions without discarding work. `background_work.cancel` removes queued work; cancel an already running plan through the existing orchestration cancellation operation. A queued/held plan cannot bypass idle policy through ordinary start polling; cancel its backlog entry before explicitly starting it immediately. Production remains in `finish_only` unless the deployment deliberately selects one of the stronger modes.

Tests cover exact replay, legacy checkpoint migration, all resolution types, invalid evidence, capacity pressure, default-disabled behavior, foreground deferral, authorization provenance, changed-plan holds, idempotency, cancellation, concurrent dispatch, and recovery after a dispatch commit. These mechanical tests do not certify that every model will interpret authorization or questions correctly; live semantic acceptance is a separate gate.

## Queue and cache pressure

Execution concurrency and pending capacity are separate. `communication.max_active_workers` defaults to 128 queued/working/canceling workers across managers sharing the worker store; `communication.max_pending_requests` defaults to 128 queued/processing control-service requests. `runtime.max_pending_controls` defaults to 256 unprocessed controls per session, and `runtime.max_pending_inference` defaults to 256 queued/running/suspended calls per backend. These are positive integer counts. SQLite admission counts and writes share a write transaction, so concurrent callers cannot exceed a bound by racing. Rejection preserves accepted work and leaves rejected worker starts unmodified. Same-session control-ID retries retain the originally accepted payload; cross-session ID reuse is rejected. Completed worker futures are released; a deferred callback cannot duplicate a replacement future.

`context.max_token_count_cache_entries` defaults to 4,096 memo entries. FIFO eviction causes recomputation, not loss of canonical tokenization evidence. `model.cache_max_bytes` defaults to 134,217,728 bytes and `model.cache_max_entries` to 16,384 combined completion/rendering/token-count entries. Cassette reads are bounded before JSON decoding. Recording beyond either cap fails explicitly and leaves the previously committed cassette unchanged, including exact replay evidence. Archive the old cassette or configure a new path before further recording; increasing a limit consumes more memory/storage. `model.cache_lock_stripes` defaults to 128 request-lock files per cassette, and in-process locks have weak ownership. Change stripe count only while all cassette users are stopped, because processes must agree on lock mapping. Existing old lock files are not deleted by deployment.

These limits bound active queues and caches, not authoritative historical evidence. Session/worker/plan histories remain durable and follow the existing archive policy. Optional embedding-index and external callback retention still require their own lifetime-pressure acceptance.

All ten SQLite store factories now close each owned connection on context exit, including setup and operation failures. Transaction commit/rollback behavior is preserved. Connections no longer depend on cyclic garbage collection to release database and journal file handles; this was a real full-suite failure at the normal descriptor limit, not merely an optional optimization.

## Unanswered-question revisions and complete orchestration inventory

Questions now retain an integer revision, update time, and `minor|normal|major|critical` importance in addition to `optional|blocking`. Importance describes reporting priority; blocking describes whether useful work can safely continue. Legacy questions begin at revision zero, with blocking questions defaulting to critical importance and optional questions to normal. The original event, question ID, source sequence, and every subsequent edit remain recoverable.

The owning worker uses `revise_question` with the current `expected_revision`, the complete revised content/criticality/importance/reason/assumption, and a revision reason. The orchestrator uses `worker_questions` (`list` or `revise`). Local transport clients use `orchestration.questions.list` and `orchestration.questions.revise`. Revisions never invent answers or resolve a question. Resolution remains the separately evidence-backed `questions.resolve` operation.

An external revision is a durable typed control, not a prose instruction inserted into user messages. Session execution ownership spans the worker turn and result preparation. An idle worker can apply the edit immediately; an active worker applies it at its next safe action boundary. A question made blocking by an applied control stops that turn before another action is selected. An in-flight action compiled before a newly queued control is rejected as stale before its tools execute. A stale expected revision or a resolved/missing question produces an explicit durable rejection. Retries with the same control ID cannot apply an edit twice, including recovery after an event commit but before the inbox acknowledgment.

The revision API reports `pending` and the committed outcome when available. Callers must not describe a queued edit as already applied. It returns the full current inventory so they can inspect the result or reconcile a version conflict.

The inventory covers every outstanding question in configured worker stores, including archived workers, with no top-N truncation. It is sorted by blocking state, importance, creation time, and stable ID. Per-worker source sequences identify each observed snapshot; this is not a global transaction across all workers. Pending revisions remain explicit. The orchestrator action context receives the entire inventory and exact recovery locators. Measured overflow uses the existing all-source semantic projection path; it never applies a fixed question cutoff.

Orchestrator instructions require reviewing every question, checking applicable guidelines and existing evidence before asking, presenting short inventories directly, and grouping large inventories only after review. Its default tools now include repository reading/search so this instruction is executable. Whether a model correctly interprets a guideline remains a semantic acceptance question, not a claim guaranteed by the schema.


## Ordinary approval delivery and waiting-worker recovery

An ordinary agent_control instruction is durably enqueued before dispatch is
attempted. The owning configured worker manager can resume an input_required
worker when that session has a pending foreground control. The transition lock
also covers a control arriving while the worker is committing its wait state;
periodic orchestration advancement recovers accepted controls after a dispatch
interruption or capacity pressure. A pending delegated-tool result remains a
separate wait, and this path does not revive archived, canceled or completed work.
A receipt confirms durable acceptance, not that an effect already happened.

Question resolution can cite the local processed-control event for an original
user instruction forwarded by the orchestrator. The control must match its durable
original-user authority by session, message and control identity. Routing prose,
bare tool output, scheduler controls and unbacked processed records do not become
user evidence. Creating a new question is distinct from resolving an existing
answered question. Completion receives the current unresolved-question inventory
and must account for applicable answered or superseded questions before declaring
the task finished. These are source mechanics; live semantic acceptance and the
installed release are separately recorded in the October fifteenth study.

Managed workers use current replayed unresolved-question state for their durable
status; question events merely occurring in the current run do not determine
whether a question remains open. A worker terminal candidate with an existing
blocking question is mechanically rejected before model completion review, with
exact question IDs returned for evidence-backed reconciliation. This gate also
operates when model completion review is disabled. It does not apply to ordinary
foreground status turns, which may answer while background input is still needed.
A question created and resolved during one run no longer falsely leaves the
worker input_required. Older incorrectly completed sessions are not automatically
resurrected by ordinary control dispatch; the experimental recovery explicitly
resumes its known test worker without new authority or repeat file writes.


## Interrupted foreground receipts and status retrieval

A processed foreground receipt without a committed final answer can resume its
original turn after process loss under the existing execution lock. Durable
turn-start records explicitly link resumed control identities. Recovery preserves
the original user message and committed tool evidence; it does not reissue a saved
tool batch. Final-answer replay and stream cursors follow those explicit links,
not an unrelated later turn. Canceled turns remain canceled, and newer pending
user corrections still reach continuation before further effects.

`agent_status_lookup` returns exact current semantic status and mechanical state
by default. Its `status_history_reference` provides count, source sequences and
hash; `include_history=true` retrieves the complete exact status trajectory.
Omission, null or false selects current status. Existing consumers that need
`status_history` must now request `include_history=true`. This is a retrieval interface,
not deletion or a claim that historical evidence is irrelevant. Models should use
the current supplied whole-system snapshot when it already answers the question.
A status report and a processed receipt still do not by themselves verify effects.
