# Transport-neutral task API

> Developer/integration API, not the ordinary user conversation port.
>
> The canonical human/user semantic layer is the persistent orchestrator. Foreground `swaag ask` and `swaag chat` reach it directly in-process by default; connected voice and chat frontends send ordinary finalized user messages to `orchestrator.message`. Task API and the protocol adapters documented below are for explicit task/worker lifecycle integration, automation, interoperability, debugging, and advanced clients that intentionally address task state. They MUST NOT be treated as equivalent ordinary user-facing entrances or used by a normal voice frontend to decide when to create a worker.


`TaskApi` is the internal command/query boundary used by the communication service and protocol adapters. Worker state and events remain authoritative; transports do not own task lifecycle semantics.

`OrchestrationApi` is the parallel transport-neutral control boundary for the user-facing orchestrator. It owns no semantic policy by itself: the orchestrator model authors durable plans and semantic branch decisions, while deterministic code validates graph structure, resource/model availability, lifecycle invariants, scheduling admission, persistence, and delivery cursors. A plan stores the overall user objective, scheduling/reporting policy, resource limits, durable worker nodes, finish/abort criteria, model route, weight, node resource request, and dependency edges with explicit conditions and output-to-input mappings. Plan revisions and dependency resolutions are append-only events. Starting a draft first performs mechanical validation and fails closed before launching any worker if the plan is empty, references an unavailable model route, binds a missing/mismatched worker, or contains an impossible declared resource request. Cycles are rejected when edges are added.

Worker replacement preserves the previous worker and its canonical session.
Each newly created plan worker receives a distinct attempt-qualified session
name, including when a previous attempt is failed or canceled. Plan/node
identity and durable worker bindings remain authoritative; a display name
does not authorize resumption or establish exactly-once dispatch after a
cross-store interruption. A replacement must be explicitly requested.
A refused original action is not automatically repeated by changing workers.

Scheduling supports sequential/exclusive release and bounded parallel release. Independent runnable nodes are ordered by plan priority. Each durable worker carries that priority as its inference weight; the backend-neutral inference coordinator applies weighted-fair virtual service within the highest effective priority class, while queue aging prevents starvation. User-facing orchestrator calls run at control priority and, when sharing a backend, preempt the exact owning worker runtime and replay its request from durable context afterward. Named model routes are configured through `communication.model_routes`; changing a bound worker to another route requires explicit worker replacement instead of silently migrating live inference.

The orchestration `get` operation also returns `execution_observation`: the exact read plan revision, each bound worker's durable status on its assigned route, the corresponding node-state observation, stale node IDs, and unknown bound node IDs. This is separate from the stored plan, node states, events, and progress. In particular, an active plan with a stored queued node may have a failed worker record; a status query exposes that discrepancy without syncing state, authoring a new revision, releasing a dependency, or starting or resuming a worker. Missing routes, missing workers, mismatched model assignments, and unknown statuses are not silently interpreted as success or as evidence from another route. Separate store reads are not a globally atomic snapshot, actual process-liveness evidence, or permission to schedule.

Plan resource limits are mechanical named numeric budgets. Nodes may declare named requests such as RAM or API slots; the scheduler accounts active allocations before release and fails closed if one request exceeds the plan limit. The `system_resources` tool supplies current host memory, swap, CPU/load, and filesystem capacity as mechanical facts; the LLM remains responsible for deciding what limits and assignments make semantic sense.

Reporting modes are `all`, `terminal`, `important`, `completion_only`, and `manual`. Worker/plan facts first become durable orchestration events. Selected user notifications enter a sequence-numbered durable outbox; critical failures bypass suppression. `notifications`, `notifications.wait`, and `notification.ack` provide resumable cursor access and acknowledgement. The loopback listener also exposes `GET /orchestration/{plan_id}/notifications` as `text/event-stream`, with `after_sequence` and `unacknowledged_only` query controls, keepalives, and terminal closure, so clients can receive push-style plan updates without owning lifecycle state.

## Caller-defined structured output

The `create` operation may include `output_schema` and `mechanical_fields`:

```json
{
  "objective": "Audit the release and report the finding.",
  "output_schema": {
    "type": "object",
    "properties": {
      "finding": {"type": "string"},
      "confidence": {"type": "string", "enum": ["low", "high"]},
      "worker": {"type": "string"},
      "state": {"type": "string", "enum": ["completed"]}
    },
    "required": ["finding", "confidence", "worker", "state"],
    "additionalProperties": false
  },
  "mechanical_fields": {
    "worker": "worker_id",
    "state": "status"
  },
  "start": true
}
```

Schemas must satisfy Swaag's portable closed-schema subset. Mechanical bindings address top-level output fields and may use `worker_id`, `session_id`, `objective`, `status`, `created_at`, `started_at`, or `run_count`. Those fields never enter the semantic generation schema. Remaining fields are generated by an LLM call that uses the central context compiler, actual schema-constrained decoding, full-fidelity evidence when it fits, and measured semantic tool-result reduction only on overflow.

The final merged object is mechanically validated against the caller's complete schema and stored in the terminal worker event. `get` returns it as `structured_output`. The ordinary textual worker `result` is always retained as the transport-independent common-denominator response.

## Optional response presentations

Task creation may include `"presentation_modes": ["visual", "audio"]`. These are optional durable derivative variants of a transport-neutral worker result; an omitted or empty array adds no presentation model calls and leaves that verified raw result unchanged. They are distinct from the ordinary chat policy: user-facing natural-language assistant/status/orchestrator messages use audio style by default unless the user explicitly requests an exact, visual, code, or machine-readable representation. `visual` runs a separately context-compiled semantic relevance editor over the exact worker result. The explicit `audio` presentation variant first uses that selected information, then runs a separate transformation suitable for clients that want a retained audio-rendered artifact. An independent constrained model call compares each optional candidate with the exact source and user request; rejected candidates receive bounded evidence-based repair, and an unverified candidate is never reported as completed.

The raw worker result remains `result`. Successful or unavailable variants, exact source/output hashes, evaluations, attempts, and failures are durable history/worker events, while `get` and task-create/start responses expose the terminal `presentations` object. Continuous workers reject terminal presentation modes because they intentionally have no final response boundary. The default remains disabled until live one-call/staged and small-model experiments justify a deployment policy.

Run the checkpointed live comparison with `python -m swaag.benchmark response-presentation --output /data/var/swaag/benchmarks/response-presentation`. Repeat with `--model-base-url` for an alternate small-model or device endpoint; results retain each model-call kind, context compilation, independent evaluation, latency, and exact rendered answer.

Status questions use a separate context-compiled operation over exact worker events and mechanical state. When `communication.model_base_url` selects a separate runtime, its constrained status output can request stronger interpretation. Swaag then sends the unchanged evidence snapshot to the main runtime at communication priority and records integrity-linked escalation request, resolution or failure events. Run `python -m swaag.benchmark communication-routing --assistant-model-base-url URL --output /data/var/swaag/benchmarks/communication-routing` before relying on a smaller model in production.

For concurrent voice or chat operation, ordinary finalized user utterances go to the persistent user-facing orchestrator through orchestrator.message. Its first constrained semantic call either answers lightweight conversation immediately with no worker, or routes substantive work into the full orchestration planner. Direct Task API worker messages and controls remain lower-level explicitly worker-addressed operations, not the default human conversation path. Genuine simultaneous inference still requires separate backend capacity or shared-backend preemption and replay. For Android, STT, TTS, and presentation routing, see voice-and-communication.md.

## Durable event cursors

`events` returns worker events after `after_sequence` with a bounded `limit`. `events.wait` uses the same cursor and waits up to 60 seconds for a new event or an input-required/terminal state; its `timed_out` and `terminal` fields distinguish those outcomes. Reissuing the request with `next_sequence` is resumable and does not depend on a live connection.

Worker lifecycle rows stay small. Stream-worthy canonical session events are linked by session ID, sequence, event ID, type, and integrity hash. A read hydrates the exact append-only source event on demand and rejects a mismatched reference; raw tool results and semantic status are therefore not copied into a second authority. The AG-UI view maps linked tool calls/results, semantic status, questions, assistant progress, and shared-state updates into protocol events. `ag_ui.subscribe` remains the transport-neutral bounded cursor wait used beneath richer adapters.

The same listener now accepts a standard AG-UI `RunAgentInput` as `POST /ag-ui` and returns unwrapped AG-UI events over `text/event-stream`. The client-owned `threadId` maps durably to one worker and each `runId` maps to exact worker-event start/end cursors, allowing an idempotent retry to replay that run without starting it twice. A newer run closes the previous stream boundary; replay reports a superseded run honestly instead of assigning later events to the old run ID. The stream starts with the supplied thread/run IDs, follows canonical worker events without holding inference admission, and closes on success, failure, cancellation, or a resumable interrupt.

`GET /ag-ui/capabilities` returns the current official `AgentCapabilities` shape. It derives the backend-tool inventory and exact input schemas from the effective runtime registry, declares only implemented protocol behavior and does not advertise a fictitious production iteration bound. SSE streaming, state snapshots, state deltas, state persistence within a thread, resumable human interrupts, and sequential client-provided tools are supported. WebSocket, binary HTTP, push delivery, sequence-number stream resume, parallel calls, and AG-UI caller-defined structured output remain explicitly false. The response is dynamic and `no-store`; unsupported methods fail with `405` rather than being mistaken for a run request.

For a new thread, the complete supplied textual conversation seeds the durable objective. Later runs add the current user request. Typed inline AG-UI image/audio/video/document data and legacy binary data enter raw attachment storage; URL/reference inputs are disclosed to the worker but never fetched implicitly. Caller context is preserved. Every accepted run binds an exact append-only shared-state revision to its run ID, includes that current state with hash/revision provenance in the worker's ordinary full-fidelity context, and emits the same value as `STATE_SNAPSHOT`; retry replay cannot replace the state originally bound to a run. An omitted state inherits the last accepted thread revision.

Only a worker session currently bound to an AG-UI thread discovers the `shared_state` capability. Its read operation returns the complete current state and provenance. Its mutation operation accepts standard RFC 6902 add/remove/replace/move/copy/test operations, but requires the exact base revision and state hash observed by the worker. Swaag applies the ordered patch atomically to a copy, rejects an invalid or no-op patch, and returns the complete current revision as conflict evidence instead of blindly merging concurrent client changes. Every successful update stores the exact resulting state, patch, state/patch hashes, source session/call, base lineage, and canonical history-event link before it is projected as `STATE_DELTA`; service startup verifies every linked update and repairs the narrow cross-store crash window from the durable patch without inventing state. The full result remains ordinary recoverable tool evidence, while semantic decisions about whether and what to change remain with the LLM. The next client run may still supply a complete replacement snapshot because AG-UI state is bidirectional. Forwarded props fail explicitly because silently discarding them would be incorrect. A `resume` entry must address the exact durable open interrupt ID; resolved payloads become user input and canceled responses use normal worker cancellation.

`RunAgentInput.tools` may define client-executed capabilities using Swaag's portable closed JSON-schema subset. A run binds the exact catalog, metadata, hash, source thread, and run ID as a durable revision. Catalog names cannot shadow any server capability. Client tools enter the same compact capability index and staged schema-selection path as server tools, so semantic selection remains model-owned and exact schemas consume context only when selected. A selected client call is validated and persisted with exact arguments and lineage, then the worker enters a distinct client-execution wait and the AG-UI run ends successfully after emitting the ordinary `TOOL_CALL_*` sequence. Parallel calls are declined because execution pauses at that boundary.

The client executes that call and starts another run containing the standard `role: "tool"` message with the matching `toolCallId`. Swaag accepts exactly the pending call, preserves content, error, metadata, message ID, request ID, and integrity-linked canonical history, then resumes the durable worker. Repeated historical tool messages must exactly match a known terminal call; unknown or altered messages fail rather than being ignored. Partial persistence and supervisor-restart windows reconstruct missing request/result history from the durable call store without duplicating events, while cancellation closes the pending call honestly.

The A2A projection accepts `send`, `get`, cursor-paginated `list`, `cancel`, and resumable `subscribe` operations. New sends create server-owned worker/context IDs; follow-up messages must cite a matching pair. Inline raw file parts enter the ordinary attachment store before execution, while URL parts remain disabled until an authenticated fetch capability exists. A send follows A2A's blocking default or returns the submitted task immediately when requested.

The communication listener serves the A2A 1.0 JSON-RPC binding on `/a2a/v1`, the HTTP+JSON binding on `/a2a/rest`, and the public Agent Card on `/.well-known/agent-card.json` without adding another state authority. JSON-RPC exposes the PascalCase task methods plus `Create/Get/List/DeleteTaskPushNotificationConfig` and `GetExtendedAgentCard`. HTTP+JSON exposes the corresponding message/task routes plus `/tasks/{taskId}/pushNotificationConfigs[/configId]` and `/extendedAgentCard`. Direct responses use protocol JSON shapes and `application/a2a+json`; direct streams contain unwrapped A2A stream responses. Both task streams and push delivery derive from the same durable worker events. Push callback credentials are AES-GCM encrypted at rest under an environment-supplied deployment key, callbacks are HTTPS-only and exact-host allowlisted, redirects are disabled, authentication header precedence matches the pinned official SDK, and delivery uses a durable bounded retry queue. Optional bearer authentication secures implemented A2A routes while leaving the well-known Agent Card public; configuration names the bearer secret environment variable and literal bearer secrets in TOML are rejected. Authenticated extended cards and ES256 Agent Card signing are implemented and tested. The pinned official `@a2a-js/sdk` 1.1.0 independently exercises task send/stream plus push create/get/list/delete and extended-card decoding over both JSON-RPC and HTTP+JSON with zero model-client access. gRPC and deployable OAuth/OIDC lifecycle remain separate work.

## Open WebUI Pipe

`integrations/open_webui_pipe.py` is a standalone Open WebUI Pipe for the localhost communication listener. It maps Open WebUI `chat_id` and `message_id` metadata through `open_webui.send` to durable conversation/worker and request/message rows, so retries and service restarts do not duplicate a known request. Each request records its initial event cursor before execution, including across retry replay. The Pipe follows progress through resumable `task.events.wait` cursors and drains bounded `open_webui.get` event pages before advancing. It returns final, failure, and blocking-question text directly instead of depending on a transient browser event connection; short `status` events are supplementary.

Open WebUI local file paths and image data URLs enter Swaag as raw content-addressed attachments with exact bytes and source lineage. The adapter does not extract them automatically. Non-local file/image references are described to the worker but are not fetched implicitly. Browser capabilities record protocol-independent `external_source_observed` history events, and the Pipe projects those integrity-linked events into persistence-safe Open WebUI `source` events with parallel document/metadata entries, URL, canonical history sequence/hash, and an explicit preview-reduction flag. Disabling supplementary status does not disable sources. Optional outbound text-artifact delivery is disabled by default and never exposes a local path. When explicitly configured, canonical artifact events produce persistent `files` events with an HMAC-signed expiring URL. The loopback listener verifies expiry, worker/session ownership, HMAC in constant time, and the artifact store's exact path/size/hash before returning `text/plain` with private/no-store, nosniff, and attachment-disposition headers. Non-loopback advertised URLs require HTTPS and the signing key comes from a named environment variable rather than durable config. Live acceptance remains blocked until an Open WebUI runtime is installed.

Task creation also accepts `completion_mode`: `natural` is the default terminal lifecycle, while `continuous` explicitly keeps semantically complete cycle results provisional and starts another context-compiled improvement cycle. Continuous workers stay in `working`, expose the latest provisional result and durable iteration events, and stop only through cancellation or a blocking LLM-authored question. Because they intentionally have no terminal completion point, they cannot declare a terminal caller output schema or presentation mode.

## Questions, provisional assumptions, and internal work

Questions are semantic control data. A blocking question carries no provisional assumption, must be disclosed verbatim to the user, and can put the worker into durable `input_required`. An optional question must carry a concrete `assumption_if_unanswered`; the exact question and exact assumption are mechanically required in the same user-facing assistant message so the user is told what the worker is assuming while work continues. Before asking, the model is instructed to inspect repository/environment state, documentation, research sources, other workers, and available tools when those can answer reliably.

General agent-owned scratch computation, disposable experiments, reusable private notes or knowledge, doability tests and temporary research material belong in the configurable agent-owned data root through `agent_workspace`; reusable private knowledge remains revisable and removable rather than append-only. Project-specific editable text, notes, configuration, source and other trackable working material should remain in the project's existing version-control structure when that fits, after its layout and policy have been inspected. Ordinary Python/shell operations in `agent_workspace` are bubblewrap isolated with no network and no host/project visibility outside that root. Project-facing shell/terminal tools remain deliberately powerful and are a separate capability boundary.

Configuration precedence is mechanically `packaged defaults < project config/local.toml < explicit config_paths in caller order < SWAAG_CONFIG file < SWAAG__SECTION__KEY environment overrides`; each effective leaf records its winning source. Startup operations logs emit a redacted effective-config snapshot, fingerprint, source ledger and parameter metadata rather than relying on an undocumented merge order.

## Controls during active work

`message` appends the exact instruction to the worker's durable pending-control queue before attempting inference preemption. A model action is accepted only against the same ordered control snapshot from which it was compiled. A newer control invalidates a stale unexecuted action; a control delivered during a multi-tool action preserves completed tool evidence and abandons calls that have not started. Controls that arrive during independent completion evaluation, response presentation, caller-defined structured output, or the terminal commit boundary keep the candidate provisional and start another run cycle. The worker's `run_count` and `worker_control_continuation_started` events expose that continuation.

The runtime does not use keywords, source-specific priority, or deterministic conflict rules to decide what a control means. The next action prompt includes every pending control verbatim and in delivery order alongside the original objective and authoritative evidence. The LLM decides whether controls refine, replace, conflict with, or can be combined with prior intent; deterministic code owns only delivery order, stale-snapshot rejection, execution boundaries, persistence, cancellation, and terminal-state atomicity.

Worker inspection keeps semantic status separate from `mechanical_status`. The mechanical projection includes the validated active run phase/substate, semantic operation kind, active mechanical object, transition sequence and stage-entry timestamps, heartbeat time, synchronous wait state, running processes, pending controls, and pending durable wakeups plus `next_wakeup_at`. Context compilation distinguishes instruction resolution, prompt serialization, token measurement, and fit/overflow; output and tool-effect validation are separately visible. Blocking model and tool operations refresh the same heartbeat independently of model-authored status text.

Due wakeups enter the same exact pending-control queue. The communication service resolves the session's durable worker owner and moves an idle worker back through `queued` and `working`; it never runs the session behind the worker store. The standalone wakeup service uses the same worker-aware dispatcher and conflicts with the communication service so two process-local supervisors cannot race. Explicit worker cancellation cancels every still-scheduled or claimed wakeup after its durable lifecycle transition and records their IDs in a separate worker event.

### Worker startup failure and lifecycle fence

The worker must verify its canonical history before it can dispatch a model
request. If that verification, history reconstruction, or initial runtime
capability binding fails, its durable mechanical state becomes failed rather
than remaining queued or working after the background job exits. The worker
event records the startup phase and exception type, without copying private
or malformed history text into the error. The existing original-model replay
refusal remains a distinct event and no failed verification authorizes
replay, tool execution, journal repair, or a new inference.

The startup observation is bound to the exact worker lifecycle cursor. A
newer cancellation/resume can return to the same status and run count; the
state transition checks for intervening lifecycle events inside the worker
store's writer transaction. Ordinary diagnostics and non-lifecycle events
do not by themselves invalidate startup. A superseded startup cannot commit
a failure or begin the later run. A worker startup failure does not certify
the history as readable: mechanical status is available through the worker
store, and canonical history reads still fail closed.

Start, resume and durable-control dispatch reserve the existing cross-process
session execution lock before publishing a queued state. The same open lock
is adopted by the worker thread and retained across local executor waiting,
execution and deferred replacement submissions. An independent manager cannot
classify an owned queued worker as an orphan, even before an active-run marker
exists. Every admission has its own durable submission identity; an older
future cannot execute a replacement admission using its earlier caller context.
Only the exact current future's completion callback dispatches deferred work.
If the executor rejects or cancels an unstarted submission, the exact still-
queued lifecycle becomes failed with a sanitized startup diagnostic and no
model dispatch. A canceled or completed older future cannot fail a newer
admission. Locks are released when the owning work and deferred submission end.

A competing manager attempting to start or resume an already-owned session
receives an explicit conflict rather than silently adding work to that manager.
After ownership is released, ordinary permitted resume can proceed, subject to
the original model-replay and delegated-tool guards. Orphan reconciliation
acquires the lock without waiting, refreshes the durable state and fences the
terminal transition against a newer lifecycle. An absent marker is not proof
of orphanhood. These ownership checks neither establish an unregistered remote
queue's ownership nor prove an earlier provider effect did not occur.

Worker archival also requires an unowned session execution lock, not merely
a canceled or completed status. Worker API lifecycle mutations share a
nonblocking, cross-process per-worker lock in `worker_lifecycle_locks/`
under the worker store root. This lock survives removal of the active
session directory and fences start, resume, control admission, cancellation,
and attachment changes until the archive mark is durable. A competing call
receives an explicit busy conflict; a caller must not assume its mutation
was accepted. Archival rejects unresolved pending controls and delegated
tool calls. The archive mark checks the lifecycle cursor inside the writer
transaction, and a marked worker cannot transition back to active state.

If a crash leaves a verified archive but no active journal before the worker
mark commits, a fresh worker admission or mutation is refused rather than
recreating history. An explicit archive request can verify the existing
archive and finish its mark. An existing execution owner still blocks this
recovery. Lock files are persistent mechanical metadata, not conversation
history; do not remove them while managers may be using the store. These
guarantees apply to cooperating managers using the same store.

Direct control receipt ingress, canonical journal writes, active-run
projection updates and ordinary history archival now share a stable
per-session mutation lock under `.session-control-locks/` in the session
root. It remains in place after active history removal. The lock is private,
empty mechanical metadata; links, foreign ownership, nonempty files and
unsafe permissions fail closed. Archive checks the existing native execution
lock without waiting while holding this stable mutation fence. This avoids
deadlock with a live turn and prevents another archive from reopening a
removed execution inode. A worker admission rechecks its active source
under the same stable fence before reserving execution; orphan recovery
refreshes the worker lifecycle before opening the legacy execution lock.

The direct history archive operation refuses an unaccepted or unverified
pending receipt. A pending queue acknowledgement with one verified original
acceptance event can be retained for later reconciliation; acceptance is
not proof that its effects completed. Worker archival still refuses all
pending controls. After verified removal, new receipts, journal writes and
active-run creation on that exact archived identity are refused, without
recreating its active history. The precreation receipt API for a genuinely
new identity remains supported. An ordinary archive can be reread
idempotently, without reexecuting the original task.

This is not a mixed-version migration or a guarantee against raw filesystem
writes or noncooperating clients. The native execution lock remains in the
legacy session directory; arbitrary direct execution-lock acquisition
outside these cooperating archive/admission paths is not qualified here.
Do not deploy mixed old/new managers against one active store. Coordinate
a quiescent upgrade and verify all consumers first.

### Opt-in direct typed terminal result (November 30)

For explicit machine callers using a split-responsibility runtime
(`model.max_semantic_responsibilities_per_call=1`), set `terminal_output: true`
alongside a nonempty semantic `output_schema`. The final model call returns
the caller-defined fields directly in a portable closed decision object,
rather than encoding JSON in an assistant string and regenerating the result
in a second model call. The other branch reports an explicit incomplete reason
and ends the worker as failed; neither that branch nor malformed output may
commit a current structured result. The ordinary textual result is the
canonical JSON representation of the successful semantic fields. Mechanical
bindings are added separately and the complete merged object is validated
at the worker commit boundary. The original model response remains in
canonical history. Resumed or revised workers retain the original schema;
a failed new run does not expose a prior successful result as current output.

This is opt-in and does not change the default worker result contract.
Continuous workers, combined-action mode, and optional presentation modes
are not supported with this option. Schema conformance alone is not proof
that the model's factual answer is correct; independent acceptance of exact
task evidence is still required. No native provider function-call or
model-selected delegation capability is implied.

### Explicit shared Q4 core entrypoint (December 1)

The enrolled SWAAG-core project uses the existing Thor Qwen 27B Q4 MTP
resident through a process-scoped shared booking. The opt-in installed
command is `swaag-core-q4` (or `python -m swaag.core_q4`). It supports the
bounded foreground `ask`, `chat`, `doctor` and `budget-demo` operations.
The ordinary launcher and dedicated Voice configuration retain their
existing behavior; do not use their legacy endpoints for new enrolled
core project inference.

The entrypoint loads its packaged core profile before any additional
explicit config. It refuses resolved alternate endpoints, alternate model
identities, unbooked operation, replay caching, configured credentials,
alternate communication model routes and token-estimate fallback. Derived
orchestrator and worker runtimes in this bounded process inherit the same
booking. The fixed, installed Infra helper owns private request admission,
direct HTTP transport and release. No model-server launch or restart is
performed. The current context capacity comes from the admitted resident's
per-slot properties, rather than a larger advertised training context or
a silent truncation to an old configured limit.

The dedicated Q4 profile's default transport allowance is 600 seconds,
matching the existing 600-second hard generation wall. This is a bounded
wait for a shared resident, not a reservation of an idle model slot.
Structured, verification and benchmark request policy takes the maximum
of its per-kind allowance and the base timeout. Explicit caller overrides
remain effective; the hard wall and the existing 600-second booked
transport ceiling remain independent guards. Cancellation, exact admission,
usage validation and no-replay behavior are unchanged. Neither the ordinary
model profile nor Voice is changed.

The December 9 recovery test used the previously installed controller and
an explicit equivalent 600-second transport/wall policy. Its distinct
tool-free typed-terminal worker returned the correct integer sum in one
original native request. The response headers arrived after 153.829 seconds,
first token after 158.03, generation completed after 158.72 and worker
completed after 206.207 seconds. The 25 canonical events, SQL and FTS
records, final typed result and both earlier unknown-outcome journals were
independently checked. Native service logs showed one slot and long
competing jobs during the earlier failure windows; a late native task had
the first failed request's exact input-token count, but historical logs did
not carry the client's request identity. This supports queue contention
as a cause, not an exact attribution or a universal latency guarantee.
A new no-action success does not establish live delegation, in-flight
cancellation, or release of the parent booking; those require their own
observed outcomes. No model or shared service was restarted.


For a broker-managed Nitro CPU job that also needs the Q4 resident, an
explicit Python-only `ManagedBundleBinding(booking_id, request_key, generation)`
can be supplied to `CoreQ4Transport(managed_bundle=binding)`. This attaches to
an **already active**, caller-owned nonpreemptible atomic bundle containing
exactly shared `nitro/managed-jobs` and shared `thor/resident-qwen-q4`.
The parent must obtain that combined grant, submit the actual managed job,
verify the job identity and current generation, and release the bundle
only after the job and its requests have finished. The adapter does not
submit a job, request a second reservation, recover a denial, implicitly
select a bundle from the environment, or release the parent's resources.

The adapter uses the fixed installed helper's existing project-scoped
`get`, `credential` and direct response operations. It verifies the
exact project, booking ID, request key, generation, scope, policy and
deadline; a fresh matching read brackets each credential issuance.
Any refused or unverified binding or credential permanently fences that
local attachment. Credentials remain private inside the response path.
The broker's current permission checks and resident gate still control
actual access. The nonsecret receipt identifies parent ownership and
local detach separately from an observed terminal lease; detaching does
not report release. The ordinary single-model CLI remains unchanged.
These additional exact checks introduce control-plane round trips;
they are not a latency improvement or a server-side atomic snapshot.
The new mode passed 434 selected source and installed regressions,
including mismatch, withdrawal, expiry, generation-change, no-child-
release and orchestration checks. Actual mixed-bundle and multi-worker
acceptance requires a separately admitted live test.

For this booked chat route, messages with leading or trailing whitespace
are encoded inside an explicit content-boundary envelope. Qwen's template
otherwise trims those boundaries. The same encoded role messages go to
the native template tokenizer and to generation; the original message
bytes and their accounting offsets remain intact. The encoding version is
part of prompt-protocol identity. Other content transformations still fail
closed; neither template trimming nor an estimated token count is accepted.
This is a core-only compatibility measure, not a Voice template change.

Model responses retain nonsecret booking identity evidence. Aggregate
slot telemetry is not requested through an unsupported route, and a
refused or uncertain streamed generation is not automatically replayed.
An absolute generation deadline can expire before the admitted transport
has returned HTTP response headers. The durable request entry records dispatch
intent, not proof that the HTTP request reached the provider. A deadline
failure records the observed header state, monotonic deadline/failure times,
received content fragments and first-fragment timing, any actually reported
backend token counts, and stream terminator state. Content fragments are not
tokens. Missing headers leave HTTP dispatch unknown; observed headers establish
a response, not completion. Neither case permits automatic replay, partial
action execution, or an inference about shared backend slot release.

The enrolled generation wrapper records bounded local connection milestones
using its own monotonic clock from stream construction: entry into the helper,
connection factory invocation, request start, connect start and return,
request-method return, response wait start, received HTTP headers/status,
and the helper's admitted response return. Missing observations remain null.
With the qualified installed helper, credential lookup precedes factory
invocation. A missing factory observation does not identify a hidden RPC
result; local request-method return does not prove provider receipt. A
non-2xx header can be recorded even when the helper refuses to yield a
response. Only fixed failure categories and, for an explicitly unverified
control RPC, the already allowed explicit cause type are retained; no bearer,
HTTP headers, response body, command, or arbitrary exception text enters these
diagnostics.

Successful booked results contain `core_q4_transport_observation`.
Transport/protocol failures retain the typed local evidence in
`booked_transport_observation`; a wall-deadline failure also retains
`booked_transport_at_deadline`, captured before local shutdown, separately
from observations at failure. Headers arriving after the recorded deadline
do not authorize reading the response body or accepting an action. A
synthetic or alternate helper that yields a response without calling the
connection factory does not establish unobserved socket milestones.
These are diagnostic facts only: no retry, fallback, cancellation acceptance,
permission, provider completion or slot-release authority is added.

A December 7 real booked-core measurement at source revision
`a2dffae5037777eeb84f2978b5a31c07c7de3065` used a distinct, read-only
historical-budget attribution task with two allowed tools and a deliberately
missing input. Its first generation admitted 3,321 required tokens within
16,384, returned from the local request method at 1.652 seconds, received
HTTP 200 headers at 123.184 seconds, first content at 128.908 seconds,
and completed at 129.969 seconds. The provider reported 5.799 seconds
prefill and 1.423 seconds decode for 26 generated tokens. The local
request-return-to-headers interval was 121.532 seconds. This is measured
local waiting, not an independently attributed server queue duration.

The accepted response invoked the actual permitted file reader, whose
missing-file error was recorded and led to a new model call. The second
generation admitted 3,926 required tokens, returned from the local request
method at 1.025 seconds, and reached the 150.048-second wall failure without
headers or content. The original effect remains unknown. No retry or final
result was accepted. The worker ended failed, its active run cleared,
and its 39 canonical events and index/FTS identities were independently
read back after reopening. This is real partial tool-error handling and
live diagnostic evidence, not a successful complete demonstration.
The wire roles observed were system/user and system/user/assistant/user;
the active contract uses JSON-schema action content, not provider-native
function-call execution. The separate native function adapter's earlier
accepted trials do not qualify this current booked Q4 route.

Do not infer that either older 90-second failure was caused by the same
wait or that a higher global deadline fixes shared model availability.
The current gateway activity signal is booking-wide; supported project
status does not retain an independently attributed per-generation arrival,
queue start, or execution record. Keep the original request evidence and
seek the missing correlation through the responsible broker/gateway owner.
No shared service, default installation or model configuration changed.

The December 9 deployed-runtime acceptance used a new, distinct, source-backed
read-only task on the exact activated Nitro package (program tree of
`dc3a4f184de2482b680cf05cfa6d098ced277f21`). The model recovered from an
actual missing-file error, read both permitted input documents and obtained
both exact arithmetic results from the calculator. Its six-field structured
terminal answer matched an independent oracle; the completion evaluator
accepted it, the worker ended completed, the active run cleared, and reopening
preserved the exact journal. Independent verification matched all 120
canonical events to the SQLite index and FTS records. All five original model
requests returned successfully, with exact budget and native role-message
evidence; the largest required budget was 5,569 of 16,384 tokens. No retries,
external effects, earlier request replay, or unauthorized tool calls occurred.

The worker completed in 148.616 seconds (171.937 seconds for the entire
process, including admission/release); observed model response phases totaled
60.899 seconds and the five actual tool event intervals totaled 0.193 seconds.
Seven scalar tokenizer event intervals totaled 9.303 seconds and five exact
full-message tokenizer intervals totaled 0.090 seconds. The five local
request-return-to-headers intervals ranged from 0.695 to 1.061 seconds.
The other 87.717 seconds of worker time are **not** a measured server queue
duration; these observations are not a complete causal partition. Both the
model and managed compute bookings were independently verified released.
The current route still uses structured JSON action content, not provider-native
function calls. This one successful live task establishes a working deployed
capability, not a population reliability estimate, cancellation/reconnection
acceptance, selective history-deletion qualification, or attribution of the
prior failed model requests. The private exact task, inputs, source provenance,
one-use runner, immutable journal, and independent verifier are retained.

The booked foreground CLI emits a final versioned
`core_q4_cli_finished` JSON receipt on stderr after its bounded attempt,
including on admission or initial metadata failure. It retains the original
nonsecret request key and any exactly bound booking identity; an unavailable
identity is not proof of no dispatch. The receipt separates command invocation
and return code, failure phase, cleanup failure, and observed booking state.
No task is started if the initial metadata check fails. A successful command
with a draining or unverified cleanup exits three, retaining command exit zero;
this does not authorize repeating the task. Reconcile the original request or
booking through the broker, without repeating request or release. Terminal
observations are not independent acceptance or a verdict about earlier
generation effects. The normal command output remains on stdout.

A separate December 9 foreground `swaag-core-q4 ask` task used the actual
deployed interpreter and a private read-only workspace. The ordinary
orchestrator read its permitted input document, called the calculator, and
returned the exact requested one-line result. The terminal response and
completion evaluator both ran. All five model calls succeeded, the largest
exact required context was 6,643 of 16,384 tokens, and the independent
readback matched all 84 canonical events to the database index and FTS
records. No background worker or unauthorized tool was created. The
command ran for 178 seconds, including admission/release. Its inner
command returned zero; the wrapper returned three because cleanup was
still draining at the observed exit. The original model booking subsequently
reached released, verified through the broker without replaying the
command or its release. This is a separate successful foreground task,
not proof of broad user-facing latency or reliability. Use the explicitly
booked entrypoint and the current dedicated runtime, not an outdated
shared PATH installation.

For booked Q4 native chat tokenization, the December 9 optimization uses
one fresh model-catalogue and native-property observation on either side of
the actual template rendering and tokenizer call. The native properties
immediately before and after the token count must match, and the two
complete protocol identities must match. These observations belong to that
one synchronous rendering, not a time-to-live cache or a reusable grant.
A fresh full protocol read after inference-queue acquisition still binds the
exact counted wire messages, capacity, template options and reserved output
before generation. Failed observations invalidate any previous count for
the same prompt. These are sampled consistency checks, not an atomic
server-side snapshot or a guarantee of detecting every transient change
between observations.

Two fixed paired real-resident metadata-only comparisons (baseline,
candidate, candidate, baseline) independently matched the exact counts of
100 and 111 tokens, the 16,384-token capacity, and the original protocol,
accounting-prompt and wire-message digests. Native rendering required six
metadata requests instead of eight; the separate dispatch check still
required two fresh requests. Rendering times were 10.760 versus 7.546
seconds and 11.130 versus 7.459 seconds. The paired total fell from 21.890
to 15.005 seconds (31.45%). No generation request was issued by those
comparisons. Across both paired observations and dispatch checks, measured
time before the helper invoked the connection factory was 23.178 seconds
in the baseline and 16.510 in the candidate. This includes local validation
and authorization, not independently attributed credential RPC or backend
queue time. The old source reproduced the extra requests; 383 guarded
selected regressions passed against both candidate source and its separately
installed package. This is measured preparation speed, not an end-to-end
task speed or general reliability estimate.

The preparation optimization was subsequently activated in the dedicated
Nitro runtime with the previous release preserved. A distinct full-worker
qualification received an atomic-bundle admission denial after the booked
model temporarily became unavailable. No model request, metadata request,
or worker session was started in that attempt; it was not replayed.

A subsequent December 9 correction rechecks cancellation after acquiring
the stream ownership lock, before entering the authorization helper, and
again before the connection factory and native HTTP request start. A
metadata waiter also revalidates the current transport scope after lock
acquisition. This prevents a canceled or expired local operation from
starting through these previously unchecked boundaries. It does not prove
that a request already started was canceled at the provider or that its
effects can be replayed. Five model-free regression cases reproduced the
old failures; all five and the full 388 selected regressions passed against
both the corrected source and its separately installed package. These
tests exercise deterministic helper/lock boundaries, not live cancellation
of an in-flight model request.

For booked core Q4 prompts that fit with the measured native request,
the exact full prompt, output minimum and safety margin determine admission.
The component breakdown is a proportional diagnostic allocation, explicitly
marked as estimated for individual context fragments; it is not an independent
tokenization of those fragments. The complete input count remains exact.
Non-context grammar measurements are preserved. If the candidate overflows,
the existing detailed prefix accounting is used before semantic reduction.
The fresh native identity, exact complete count, wire-message binding,
capacity check after acquisition and provider usage validation are unchanged.
The recorded `component_accounting` mode distinguishes these cases.

A missing stream terminator is not completion. Booked metadata failures
carry only an allowlisted reason and, where observed, the HTTP status.
Duplicate fields, nonfinite values, invalid encodings and malformed
metadata are refused; raw errors, credentials and response bodies are
not exposed. For the opaque `control_unverified` helper failure, the
controller and initial CLI failure receipt also retain a bounded local
`control_observation`: elapsed metadata transport time, and an allowlisted
kind derived only from an explicitly chained exception type (subprocess
timeout, invalid JSON/encoding, OS/subprocess/value/type error, or
unclassified). Nonzero exit, oversized result and malformed envelopes may
all remain unclassified because the helper deliberately hides its reply.
The elapsed interval includes the metadata transport attempt, not a measured
remote execution duration. No raw command, stderr, response body, credential
or private exception text is persisted. This observation neither retries a
control operation nor changes existing dispatch/admission guards.
For an opaque failure while obtaining a parent-owned bundle credential,
the exact local stage is also recorded: the binding read before credential
issuance, credential issuance itself, or the binding read after issuance.
The same fixed phase is available in booked generation transport evidence.
Ordinary helper failures without a locally observed stage retain null.
These observations do not disclose the remote reply, prove the underlying
remote cause, grant a retry, or classify a previously dispatched generation.
The attachment remains fenced immediately on any failed credential bracket.
Successful HTTP status alone is not evidence of valid
metadata: every booked native chat accounting observation requires the
expected model alias and a positive integer live context limit. Explicit
token counts and all supplied token-ID lists must agree; invalid or
conflicting values are refused before budget admission. A changed
template, message content or catalog identity also produces a typed
metadata failure. These checks are scoped to the booked core transport,
not the generic or Voice provider dialects. This error is not a verdict
about any previous generation.
After an actual completed booked response, aggregate provider prompt and
completion counts must be present, positive integers and consistent with
the normalized response. An optional total must equal their sum. The
prompt count must equal the exact admitted input; the completion count
must not exceed the reserved output or total context allowance. A streamed
event count cannot substitute for missing provider usage. Reject a
contradictory response before decoding or authorizing its proposed action;
record the actual received response as rejected evidence, not an accepted
model decision. This is a conservative booked-core contract, not proof
that every backend reports usage under the same counting convention.
The rejection is neither a pre-send denial nor an uncertain delivery.
The exact failed worker or orchestrator receipt must not regenerate it,
including fast-stage fallback or interruption before the terminal record.
The durable orchestrator failure fence remains active after a model-profile
change, including an unconsumed receipt. Look up exact receipt-linked
failure rows rather than loading unrelated model responses.

For all model profiles, a sent or uncertain inference failure binds the
exact active receipt. Neither quick-to-deep fallback, a reconnect, a
worker resume nor a direct automatic session continuation may regenerate
that original. An explicit admission refusal bound to a receipt also
blocks automatic fallback, without relabeling it as a sent request.
An unclassified client, callback or decoder exception after the write-ahead
dispatch boundary is also uncertain: it must not enter a generic semantic
retry loop. Only explicit pre-send evidence permits bounded connection
recovery. Exhausted pre-connection attempts record that no HTTP request was
sent, preserving recovery of pending user controls without guessing that an
unverified request was harmless.
A write-ahead dispatch record left by an interrupted process must have a
matching durable call-and-attempt resolution. A response for another
attempt or a completed local scheduler slot cannot discharge it. An
explicit pre-send result or the existing exact coordinated preemption
resolution can close its own attempt; missing legacy evidence is not
guessed safe. Recovery authority comes from the original hash-linked journal, not
its derived SQL search index. A compact process-local lifecycle view is
built from the verified original, advanced only after a matching source
append, and invalidated by an external file change. Archived histories
are verified against their complete chain and recorded event count.
Workers and direct session entry use the same recovery decision.
The original receipt cannot be regenerated merely by opening another
entrypoint or by missing or changed index data. Completed receipt replay
verifies the selected index rows against the canonical event identities
and payload hashes before returning an answer. Archives use the exact
canonical source and require full readback before removal of active
history; an archived session identifier cannot silently create a new
active history, including through the low-level create API. An independently
authorized new session remains possible. Before executing pending controls,
the controller checks their exact identities against canonical processed
events. A stale queue row or interrupted update is not fresh authority;
the controller refuses automatic replay and preserves the original for
explicit reconciliation. A reconnect limited to retrieving a committed
answer cannot start a pending request.
Exact history windows and filtered delivery pages now check both page
membership and returned payload hashes against canonical event identities.
The warm cache retains at most sixty-five thousand five hundred and thirty-six
compact identities per live history root, without retaining full bodies.
An oversized history is streamed for verification rather than expanding that
cache; cold reads can still require a complete source scan. Archived pages
verify the complete event chain and recorded count on a cold read. These
checks detect missing and changed lookup rows; they do not establish an
external cryptographic anchor against a fully rewritten archive, certify
every other search/projection query, or implement selective user deletion.

If metadata preparation fails after a turn has started, the journal
records a failed terminal outcome with actual committed tool-result
count, admitted budgets and the sanitized diagnostic, but no invented
assistant answer or typed result. Reopening retains that failure. An
exact orchestrator receipt associated with this failure cannot be
automatically replayed. A failed, still-pending receipt remains visible
for explicit resolution instead of being silently consumed; subsequent
queue processing must not replay it. The booking lifetime is
bounded; a long conversation can end with an unavailable grant rather than
silently acquiring a second one or falling back to another resident.
Use existing project coordination and resource admission before running
an enrolled workload; the foreground entrypoint is not a permanent
service manager, nor does it change any generic host configuration.
Historical benchmark originals and their original model profiles remain
immutable. Successful controller tests do not establish the resident's
actual answer quality or independent broker accounting.
