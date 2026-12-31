# SWAAG manual

SWAAG is a local-first autonomous agent runtime. Append-only session history and durable worker/event stores are authoritative; user interfaces and protocol adapters are projections over that state.

## Foreground execution and optional serving

SWAAG is a program. The persistent user-facing orchestrator is the intended human conversation layer. The foreground `ask` and `chat` commands use it directly in-process by default. The communication serve command exposes the same layer as orchestrator.message for local clients such as a voice gateway; the listener is an explicitly started foreground or network interface, not a required boot daemon. Supplying an explicit session to `ask` or `chat` selects a lower-level direct agent session for development, benchmarks, or advanced control. Other direct worker operations remain available for programmatic control. A supervisor is an optional deployment choice, not a prerequisite for in-process workers.

## Architecture

SWAAG has three capability layers. Layer 1 is the agent harness: model calls, exact context compilation, durable history, inference admission, cancellation/replay, worker lifecycle, completion evaluation, and transport-independent task state. Layer 2 contains repository-owned system capabilities such as history, notes, prompt instructions, filesystem/workspace access, shell/process control, attachments, artifacts, wakeups, and shared state. Layer 3 is open-ended external capability such as MCP servers, browser automation, OCR, databases, proprietary APIs, and document converters. Layer 3 is optional and never becomes core merely because it is useful.

A worker remains a sequential agent loop. Multiple workers may run independently while inference capacity is centrally scheduled. Communication is a separate control path so a busy worker does not have to stop merely because the user asks a status question.

## Installation and validation

For development, create a virtual environment and install the package in editable mode. Production service environments should use `scripts/install-runtime-env.sh`, which installs the pinned runtime under `/data/var/swaag` rather than depending on a user home directory. The installer now runs the existing read-only source/package/SQLite preflight **before** it reports success: it rejects SQLite older than 3.51.3, missing FTS5 or installed/source drift. A failed preflight means the runtime is **not** release-ready even when dependency sync succeeded; inspect its JSON reason and correct the Python/SQLite environment before attempting a deployment. This is a post-install safety gate, not an atomic upgrade or a live-process check. Never run the installer against an active service environment without an authorized, coordinated deployment and rollback plan.

Use `python -m swaag --help` for the main CLI, `python -m swaag.benchmark --help` for benchmarks, and `python -m swaag doctor` to check the configured model endpoint and constrained-output path. The deterministic regression suite is `python -m pytest -q` from an environment containing the project test dependencies.

### Nitro dedicated runtime and release activation

On Nitro, use the canonical `/data/bin/swaag` launcher rather than a bare
`swaag` resolved from a shared Python environment. The launcher loads the
private SQLite library for the agent process and restores the caller's library
search environment before tool execution. For direct interpreter/package
verification on this host, set `LD_LIBRARY_PATH=/data/var/swaag/runtime-lib`
for the verification command. Do not replace the operating-system SQLite or
install into the shared `/data/venv` environment.

Stage a non-editable wheel with its pinned dependencies in a dedicated,
versioned runtime release. Verify the actual installed package against the
canonical source, including SQLite/FTS5 and interpreter dependencies, before
any activation. Check active processes, dependencies, and services, then use an
admitted, reversible deployment while no runtime consumer is active. The
canonical `/data/var/swaag/venv` path may be an atomic link to a qualified
release; retain the complete preceding environment for rollback. Never run the
ordinary installer against that active link as though it were a disposable
staging directory. On an uncertain activation, inspect the exact link, original
directory identity, and active consumers before any repair; never replay a
possibly committed operation. A source comparison using a resolved release
path alone is insufficient: also verify the package actually imported through
the canonical launcher path.

The December 9 Nitro activation qualified the program tree of SWAAG revision
`dc3a4f184de2482b680cf05cfa6d098ced277f21` (235 installed files),
Python 3.12.3, SQLite 3.51.3 and FTS5. The old directory was preserved and
314 prior package/metadata files were verified unchanged. An initial
isolated check incorrectly expected `read_file` with stateful tools disabled;
the atomic switch was rolled back and the original directory and files were
verified before a distinct corrected deployment. The final canonical CLI
checks confirmed an empty isolated session store and both the restricted
pure-tool and explicitly scoped read-only tool policies. The shared
PATH-selected Python environment was left unchanged, no optional service was
started, and no existing conversation history was modified. These checks
establish installation and offline CLI behavior, not real model-task success.
For enrolled core inference, continue to use the explicitly booked Q4 entrypoint
described in [the task API](task-api.md#explicit-shared-q4-core-entrypoint-december-1);
do not use the legacy unbooked foreground endpoint as a workaround.

## Main model

Configure the worker model under `[model]`. `base_url` selects the live endpoint. SWAAG supports llama.cpp and capability-discovered OpenAI-compatible backends through a neutral model-client interface. Context capacity, serialization, structured-output support, tokenizer behavior, and model identity are discovered where available; explicit fallbacks are recorded rather than silently guessed.

The packaged endpoint is a development default. Override it in deployment configuration. Keep `model_identity` empty when the backend can be fingerprinted. Set a remote context fallback only when the deployed limit is actually known.

## System and external tools

`[tools].enabled` controls Layer 2 capability exposure. Disabling a system capability also disables its automatic context contribution; disabled notes or prompt instructions are not silently injected by Layer 1. Filesystem roots, stateful behavior, side effects, and shell privileges remain mechanical policy.

The explicit-only parser recognizes a concrete named capability such as `use only read_file` or `use the calculator tool only`; generic wording such as `use only the permitted real tools` does not name a capability and must not be interpreted as a request for a tool called `permitted`.

For a **strictly tool-free** foreground or recorded-speech acceptance test, use
`[tools] enabled = []` together with `staged_discovery = false`,
`allow_stateful_tools = false`, and `allow_side_effect_tools = false`.
The configuration loader accepts the empty allowlist, and the canonical
foreground orchestrator preserves this explicit deny-all request instead of
substituting communication defaults. The registry exposes no system capabilities
or tool-loader. Ordinary nonempty configurations retain their existing
orchestration tools. Leaving staged discovery enabled still
exposes its explicit `load_tools` capability, so disabling side effects alone
is not a sufficient tool-free contract. This is a mechanical tool-scope boundary,
not speaker verification, an authorization grant, or proof that an LLM's reply
is accurate. Keep test sessions and logs in an isolated private runtime root.

External tools are configured separately. MCP and other external catalogs are schema-discovered and semantically selected, but missing optional Layer 3 systems do not make the core unhealthy. Shell can be a host-dependent fallback when permitted without turning invoked programs into SWAAG dependencies.

Stateful and side-effect tools must write a durable dispatch intent before
entering their callable, including tools that manage their own execution
timeout instead of using the controller's thread pool. An interrupted tool
with a committed intent but no matching terminal receipt is uncertain and
cannot be replayed automatically, even if a partial output artifact exists.
Inspect and independently reconcile the original effect; do not treat an
artifact as a completed tool receipt. Legacy caller-managed histories without
a dispatch intent are also fenced when an output artifact follows a tool call
with no matching terminal receipt; the artifact establishes execution, not
successful completion or safe replay. The regression
`tests/test_effectful_tool_dispatch_recovery.py` covers the caller-managed
interruption boundary and refusal to append twice.

Queued voice operations retain an authoritative cancellation receipt. A
concurrent voice worker may withdraw the same pending control before the
request-side cancel call finishes; the API may acknowledge cancellation only
when the durable control row is confirmed canceled. A missing or processed
control is not a successful no-action cancellation and must not be described
as reversing already committed effects. This preserves duplicate-operation
and active-action uncertainty boundaries.

## Conversation and sessions

`python -m swaag ask` runs one foreground user turn through the persistent orchestrator and `python -m swaag chat` provides an interactive foreground shell over that same orchestrator. No communication listener is required for either command. Supplying `--session` explicitly selects the lower-level direct agent-session path. Sessions are durable and can be inspected with the session, state, history, notes, and reader commands. Controls sent to active work are appended durably and reconciled semantically by the next model call rather than interpreted by keyword rules.

For local `ask` or `chat`, the packaged default `tools.read_roots = ["."]` now resolves to the containing Git project's root when invoked from inside a repository. Running `/data/bin/swaag chat` inside Infra's `bin` therefore uses `/data/infra`, so `libexec` can be listed without guessing a different directory. Outside a Git repository, the default stays at the invocation directory. A configured nondefault `tools.read_roots` remains authoritative; `swaag chat --root /path/to/authorized/project` and `swaag ask --root /path/to/authorized/project "request"` explicitly select a directory for that invocation, rejecting nonexistent or non-directory arguments. Effective roots are represented in the configuration fingerprint. Existing persistent orchestrator sessions durably record a changed root before the next tool action and clear only the now-stale in-memory workspace-file projection (including its prior-root contents and change lists); append-only original evidence remains intact. Changing a root does **not** silently widen it to all of `/data`, override side-effect policy or authorize reading other protected directories. The filesystem refuses absolute paths outside the effective root. When the user explicitly requests a forbidden absolute path, the foreground turn returns that exact path, the active root and the access restriction; it does not silently search a sibling or a matching file in another directory.

During staged capability discovery, a named path in the current workspace is a workspace-file request: the selector prefers `read_file` (or `read_text` for explicit text or note requests) and reserves `read_attachment` and `read_artifact` for explicitly identified attachments or persisted tool-output artifacts. Arithmetic requested in the same task may be selected in the same bounded capability set as source reading; the actual tool execution order remains a separate model decision. This guidance prevents semantically similar but wrong reader capabilities from consuming turns before the actual workspace operation.

Staged capability discovery may return a bounded set of relevant capabilities in one semantic selection, rather than forcing one inference per capability. The model still owns which capabilities are relevant; deterministic validation rejects duplicates, unavailable capabilities, the loader itself, and more than the bounded selection size. This reduces repeated inference latency without moving semantic capability choice into Python.

When a turn has already produced verified source-reading and calculator receipts for a request that explicitly required both, the controller does not spend another capability-discovery inference to ask whether more tools are needed; it proceeds to the terminal response and leaves completion evaluation to verify any remaining work.

The `list_files` tool uses the configured `agent_data.max_list_files` file limit, reports `truncated` when not all entries fit and validates that boolean against the tool's exact declared output schema. Other explicit filesystem reads and searches retain their independent boundaries. Ordinary turns are bounded by `runtime.max_turn_actions` (default thirty-two), `runtime.max_identical_tool_failures` (three) and `runtime.max_completion_rejections` (three), in addition to the separate structured-output recovery and model timeout budgets. These are mechanical **stops**, not completion approvals: exhaustion yields an explicit incomplete response with a recorded reason. Repeated attempts to load already available tool schemas receive one corrective response and then terminate on the second redundant discovery attempt; the history records the attempted tool names without manufacturing new capabilities. Repeated successful tool actions remain permitted within the action budget, and a user control can still supersede a stale model action. Bounded exceptions prevent an exact `read_file` or `list_files` observation from being repeated indefinitely without an intervening productive tool: after two identical successful observations in one turn, that exact action is rejected and the model receives explicit recovery guidance to use the evidence it already has. While that recovery is pending, a terminal no-tool action is also rejected until another permitted tool produces a new result; this prevents an incomplete fallback answer from bypassing the recovery step. When a user marks multiple different tools "exactly once", recovery after a consumed tool must still permit any other explicitly required tool that has not yet executed. The controller excludes already-consumed exact-once tools, not the entire exact-once set. This also applies when the rejection occurs during tool-choice validation before the remaining tool schemas have been loaded. The recovery controller must explicitly discover a preferred but unloaded required capability before enforcing the preferred-tool execution constraint. A load_tools call that loads that exact preferred capability is permitted as discovery, not rejected as an attempt to execute a different tool. The current installed Nitro CLI and its ongoing sessions must be separately checked before interpreting a canonical source commit as a live deployment; do not install new code into an actively running process or restart Thor's shared model to make a test pass.

## Official user-facing interface

The single canonical human/user semantic layer is the persistent orchestrator. Foreground users reach it directly with `ask` or `chat`; a voice gateway, chat UI, or other connected user-facing client sends every finalized ordinary user message to `orchestrator.message`. The persistent orchestrator is the only component that decides whether a message needs a worker.

Task API create/start/message/cancel, direct worker controls, AG-UI worker runs, A2A task operations, MCP calls, and similar surfaces are developer/integration-level interfaces. They exist for explicit task automation, protocol adapters, debugging and operations, and integrations that intentionally manipulate known task or worker state. They are not alternative ordinary user conversation interfaces.

A user-facing integration MUST NOT implement its own rule for deciding that speech should become a worker task. It sends the text to orchestrator.message. The orchestrator either answers directly or performs orchestration.

## Durable workers and Task API

`TaskApi` is the transport-neutral programmatic worker boundary. Clients can create/start a worker, inspect it, send a message or redirect, cancel it, resume an input-required worker, archive terminal work, add/list attachments, and consume durable events with bounded cursors. The worker `result` remains the universal conversational output. Structured output and response presentations are optional augmentations.

Long work is resumable because state does not live in a socket. Retain worker/session identity and the latest event cursor. `events.wait` provides bounded long polling; AG-UI, A2A, and other adapters project the same durable lifecycle.

## Response presentations

A task may request `visual`, `audio`, or both presentation modes. The canonical verified worker result remains authoritative. Visual relevance selection and audio rendering are separate model operations with independent constrained evaluation. Audio rendering produces listenable prose and uses context-sensitive numeric precision: irrelevant machine precision may be simplified, while thresholds, identifiers, paths, code, timestamps, versions, and other meaningful exact values remain exact.

When TTS is used, prefer the verified `audio` presentation over speaking the raw worker result. Keep the canonical result for history and inspection.

## Configurable worker and communication backends

The main worker uses `[model]`. Setting `[communication].model_base_url` creates a separate runtime used by the persistent user-facing orchestrator and specialized communication operations. The ordinary orchestrator still performs full action planning and decides whether to delegate; this configuration alone does not create a small reader handing work to a stronger planner. Model size and process count are experimental choices, and an independent endpoint must be qualified for correctness, actual capacity and resource use.

The separate targeted-worker status/history operation uses restricted communication tools and durable worker evidence with current runtime state. That operation can request stronger interpretation and retain escalation provenance. It is not the ordinary human-message dispatch boundary. Finalized ordinary task changes reach the orchestrator, which issues authorized worker controls with exact user-source provenance.

True simultaneous inference requires actual backend capacity. Two URLs that ultimately share one single model slot do not create concurrency. Use separate model servers/devices or a backend with enough parallel slots. SWAAG's scheduler gives communication/control traffic higher mechanical priority and uses aging to avoid worker starvation.

The communication service is disabled by default. Enable `[communication].enabled`, set `model_base_url` when using a second model, and start `python -m swaag communication serve`. The raw listener is loopback-only by design. Non-local clients should use an authenticated TLS gateway or supported protected adapter rather than exposing it directly.

## Voice and Android

Voice is a client/communication layer, not another SWAAG core. Keep microphone capture, VAD, speech-to-text, wake-word or push-to-talk behavior, text-to-speech, playback, and immediate local barge-in in the Android application or another external voice service.

Send semantically completed, finalized user turns to orchestrator.message as authoritative text. An STT-final segment or pause alone does not establish that the user has finished their instruction. Do not continuously append unstable partial STT hypotheses to durable history. Keep the persistent orchestrator conversation identity across reconnects. Lightweight conversation is answered directly by the orchestrator; substantive requests are delegated only when the orchestrator decides work is actually required. Retain plan and worker identities after delegation for progress and results. Explicit worker control and cancellation APIs remain available for lower-level clients.

Speech detection during TTS may trigger reversible local attenuation or a pause. Distinguish an intentional interruption from a backchannel, hesitation or noise before canceling playback or changing an authorized task. Retain corrections and resume playback when appropriate. Submit the new authoritative turn after semantic completion; provisional transcription must not authorize consequential actions. SWAAG supports inference preemption, stale-action invalidation, exact context reconstruction and durable continuation. Streaming delivery is independent of speech consumption; reconnect using the same receipt identity and event cursor.

For final spoken answers, request `presentation_modes=["audio"]` and send the verified audio text to TTS. Ordinary heartbeat, tool execution, queue state, and internal progress should normally stay visual or silent. Speak blocking questions, important failures, requested status answers, and final user-facing answers.

The worker or Task API exposes durable delegated-task lifecycle and terminal presentations. Ordinary voice and chat turns use orchestrator.message; after delegation, Task API or AG-UI can carry worker events, cancellation, and final presentations. The specialized communication-status path remains for targeted evidence-grounded worker status questions.

## Interruption, cancellation, and status

A new worker message is persisted before inference preemption. A model action compiled from an older control snapshot cannot execute after a newer control arrives. Completed tool evidence is retained and unstarted calls are abandoned. Controls arriving during completion evaluation, response presentation, structured output, or terminal commit keep the candidate provisional and start another run cycle.

Cancellation is a distinct mechanical operation. Backends that cannot truly suspend transformer state are represented honestly: SWAAG cancels the active request, reconstructs exact context, and replays when appropriate rather than claiming bit-for-bit suspension/resume.

Status combines deterministic liveness with semantic interpretation. Mechanical state, heartbeat, active operation, processes, waits, controls, and wakeups remain readable even when semantic status generation fails.

## Protocol adapters

`python -m swaag communication serve` hosts the loopback communication/control service. AG-UI projects rich run/event/state/client-tool behavior. A2A projects durable external task interoperability. The Open WebUI Pipe maps stable chat/message identities onto workers and cursor-based events. MCP is a capability protocol, not the task protocol. See `docs/task-api.md` for the precise supported subsets and limitations.

## Files and attachments

Attachments enter as raw content-addressed bytes plus metadata and provenance. SWAAG does not automatically OCR, transcribe, convert, or semantically inspect every upload. Interpretation belongs to selected Layer 3 capabilities or explicitly enabled shell tooling. This preserves original evidence and avoids hidden preprocessing becoming another authority.

## Persistence and recovery

Session history is append-only and hash-linked. Worker lifecycle and protocol projections retain integrity-linked references to canonical events. Context compaction never replaces authoritative history. Exact sources remain recoverable after projections, repeated compaction, and process restart. Wakeups, controls, questions, failures, shared state, tool results, attachments, and prompt-instruction provenance survive restart through their owning stores and event links.

## Observability

Operational telemetry is not semantic history. OpenTelemetry traces and metrics cover model operations, inference admission, tools, context budgets, reductions, protocol requests, workers, and durable correlation IDs without replacing append-only SWAAG history. The communication service can export OTLP when standard environment configuration is present.

## Security and deployment

The raw communication listener and MCP HTTP binding are loopback-oriented. Do not expose them directly to an untrusted network. Use TLS termination and authentication at the deployment boundary. A2A has optional bearer protection and requires an HTTPS public base when enabled. Tool permissions, filesystem roots, side effects, shell privileges, external credentials, and attachment fetch behavior must be explicit.

## Troubleshooting

If the enrolled Core-Q4 task is already admitted and its live context capacity has been verified, SWAAG reuses that capacity for subsequent model decisions in the same booking instead of re-querying `/props`; a new booking performs a fresh verification. This avoids turning a transient broker-control metadata failure into a mid-task failure after valid tool receipts already exist.
After a successful foreground Core-Q4 task, the CLI may observe the booking in `draining` state while the resource broker finishes native quiescence. It now makes a bounded read-only `get` reconciliation of that exact booking and generation before deciding its process exit status. It never repeats release or model generation. A still-draining or unverified lease retains the nonzero cleanup status and an explicit receipt, even when the user-facing task itself succeeded. Parent-owned managed bundles are excluded from this reconciliation.
If the model is unreachable, use `doctor` and verify endpoint, health, identity, context capacity, and structured-output support. If a worker appears inactive, inspect mechanical status and event cursors before relying on semantic status text. If work is waiting for input, resume the exact open interrupt/worker. If an external capability is absent, verify its catalog/MCP configuration; optional Layer 3 failure is not core failure. If a voice client cannot converse while the worker is busy, verify that the communication model really uses an independent endpoint or that the shared backend has spare inference capacity.

## Reference map

Read `docs/design-principles.md` for the semantic/mechanical boundary, `docs/tool-architecture.md` for the three capability layers, `docs/context-management.md` for context budgeting and projection, `docs/task-api.md` for programmatic worker/protocol behavior, `docs/voice-and-communication.md` for voice and two-model deployment, and `docs/security-boundaries.md` for security. `docs/benchmark-methodology.md` and `docs/live-benchmark-results.md` describe validated evidence. `docs/TODO.md` records remaining partial or unvalidated work and must not be read as completed functionality.

### Read-only live-session evidence metrics

`python scripts/live_trace_metrics.py PATH_TO_COMPLETE_HISTORY.jsonl [MORE_TRACES...]`
reads previously recorded, actual session event histories without requesting a model, invoking a tool, or replaying a user action. The script reports event counts, tool names, independently recorded completion and turn-finish flags, measured wall-clock span, and the sum of inference-request start-to-finish durations by kind. It excludes prompts, tool arguments, file contents, and assistant text. A trace without an independent `complete=true` verdict and a `turn_finished` receipt is **not** accepted, even when its tools succeeded. A completed trace does not prove a task was semantically correct: separately compare the actual tool outputs and user answer to fixed expected results, and inspect permission and cancellation receipts when relevant. The model-duration sum is **not** CPU/GPU utilization or model-only token generation time; it includes request-side overhead and can differ from total wall time. Trace metadata may contain private information, so keep original JSONL files in protected project evidence storage rather than publishing them.

### Reproducible isolated multi-step acceptance

The optional script `scripts/acceptance_demo.py` creates a fresh private workspace and session for a fixed read-file plus calculator task, and checks the real tool results, exact total, independent completion verdict, user-facing answer, and unchanged input/guard files. It does **not** make a model request unless invoked with `--run`. In ordinary standalone mode the installed Core-Q4 entrypoint obtains its own authorized broker booking. When a managed job already owns an atomic parent booking containing both `nitro/managed-jobs` and `thor/resident-qwen-q4`, pass its nonsecret identity explicitly with `--managed-bundle-booking-id`, `--managed-bundle-request-key`, and `--managed-bundle-generation`; the entrypoint verifies the exact active generation, obtains its credential internally, and never requests or releases the parent booking. For example, `swaag-core-q4 --managed-bundle-booking-id "$BOOKING_ID" --managed-bundle-request-key "$REQUEST_KEY" --managed-bundle-generation "$GENERATION" ask --root /path/to/private/workspace "Read the source files and write the requested result."` The managed-job parent remains responsible for recording the process consumer and releasing the bundle after verified exit. Do not separately request a second Q4 booking for that managed-bundle path. The `scripts/acceptance_demo.py --run` example below remains the standalone-booking path. The script never automatically retries an uncertain operation. It retains a private receipt, source fixture, and CLI log for audit. For a locally owned booking, a still-draining or unverified lease retains the nonzero cleanup status and an explicit receipt. A parent-owned bundle is different: successful task completion is accepted only when the exact active parent binding was verified and the child detached cleanly; the parent lease remains active for the parent to release. A timed-out or unverified run is not an accepted demonstration; never infer a complete task from a calculator result alone.
### Sanitized Q4 control-failure receipts

When the enrolled Core-Q4 controller receives an unverified protected metadata operation, the CLI receipt records only the allowlisted metadata method/path and bounded local control observation such as the failure kind, elapsed time, and local credential-binding phase. It never includes credentials, raw helper output, request bodies, response bodies, or private control commands. This applies to both the `/props` preflight and `/apply-template` metadata boundary. A `control_unverified` observation on the idempotent standalone `GET /props` context preflight may be retried at most twice. The controller never retries `POST /apply-template`, an inference request, or any parent-managed bundle operation after an uncertain result, and it never infers that the model request was successful.
