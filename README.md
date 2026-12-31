# SWAAG

SWAAG has one canonical semantic human/user conversation layer: the persistent orchestrator. Foreground `swaag ask` and `swaag chat` use that orchestrator directly in-process by default, with no listener or daemon required. The explicitly started communication interface exposes the same layer as `orchestrator.message` for voice clients, chat frontends, and other integrations, which MUST send finalized user messages there. The persistent orchestrator answers lightweight conversation itself and decides when substantive work requires workers. Task API, worker message/control operations, AG-UI worker runs, A2A task operations, MCP, and similar lower-level surfaces are developer/integration APIs; they are not alternative ordinary user conversation ports and MUST NOT be used by a voice/chat frontend to decide or create workers on the user's behalf. An explicit `--session` on `ask` or `chat` intentionally selects the lower-level direct-session path for development, benchmarks, or advanced control.

## Canonical user entry point

**Use the persistent orchestrator for every ordinary human message.** Use foreground `swaag ask`/`swaag chat` locally, or `orchestrator.message` when a client connects through the explicitly started communication interface.

The required semantic topology is: user text -> persistent orchestrator -> optional workers chosen by the orchestrator. A connected STT/chat client reaches it through `orchestrator.message`; the foreground CLI reaches it in-process.

Do not connect a normal voice/chat client directly to Task API create/message/start, AG-UI worker submission, A2A task submission, or a worker session. Those interfaces exist for SWAAG internals, explicit developer tooling, protocol interoperability, automation, and advanced integrations that intentionally address task/worker state. They bypass the ordinary user-entry contract.


The model owns semantic choices. Python owns schemas, constrained decoding, path and permission policy, exact context accounting, tool execution, persistence, replay, retries, and deterministic verification. The runtime never silently repairs semantic output with hard-coded planner logic.

When a direct-session user explicitly requires a named tool and says "Do not use any other tool", staged discovery limits the exposed tool schemas and capability selection to that named tool. This is a tool-selection restriction, not an authorization grant. An ordinary request without that explicit restriction keeps model-directed discovery; the independent completion check still verifies observed tool evidence. If a request explicitly limits execution to a capability that is not enabled, the runtime now stops before model inference with an explicit incomplete result; it does not invent a tool result or substitute a different capability.

## Runtime environment

Swaag is a standard `pyproject.toml` package. Development environments may live in the checkout, but installed programs and optional services use a reproducible runtime environment under `/data/var/swaag` so service execution never depends on a user's home directory. `uv.lock` pins the resolved dependency graph, and `scripts/install-runtime-env.sh` installs the required Python under `/data/var/swaag/python`, creates `/data/var/swaag/venv`, and synchronizes only the base runtime dependencies unless extras are explicitly requested.

## Design documentation

The implementation is intentionally small while the intended harness architecture is broader. Read these before architectural changes:

- `doc/infra-guideline-engineering-handover-2026-10-21.md` — latest SWAAG-specific Infra guideline implementation, exact deployed/tested scope, unresolved engineering gates and source-linked cross-project handover.
- doc/fast-worker-status-freshness-2026-10-22.md — tested question/progress semantic-cursor freshness fence for first speech; live-model release checks remain open.
- doc/worker-revision-timestamp-collision-2026-10-22.md — independently reproduced and tested durable worker lifecycle freshness correction.
- doc/fast-worker-claim-evidence-2026-10-22.md — source-verified live worker count claims and graceful full-controller fallback.
- doc/fast-final-receipt-worker-state-fence-2026-10-22.md — final receipt-lock worker snapshot freshness correction; no live deployment claim.
- doc/fast-worker-revision-sqlite-lock-admission-2026-10-22.md — bounded read-only SQLite freshness checks for responsive first speech under database contention.
- `/data/infra/docs/infra-guideline-cross-project-status-2026-10-21.md` — companion Infra-owned full-topic ownership, historical source, verification and open-project status ledger.
- `docs/guideline-comparison-2026-10-15.md` — historical October fifteenth audit; read the newer handover before claiming a present-day compliance status.
- `docs/design-principles.md` — semantic/deterministic boundary, agent behavior, tools, communication, interfaces, and current-versus-target scope.
- `docs/tool-architecture.md` — enforced three-layer boundary between the core harness, repository-owned system tools, and unbounded external capabilities.
- `docs/context-management.md` — primary implementation contract for per-call context calculation, output reservation, history projection, summaries, and tool-result sizing.
- `docs/engineering-workflow.md` — recording-derived risk, research, simulation, and layered-verification contract for software work.
- `docs/deterministic-policies.md` — audited hard/mechanical production policies and the semantic branches they must never replace.
- `docs/hmi-design-requirements.md` — researched information-integrity, readability, control, touch, tooltip, accessibility, and physical-device validation contract for clients.
- `docs/research-and-standards.md` — external systems, protocols, benchmarks, and research discipline.
- `docs/task-api.md` — durable worker operations and caller-defined structured output.
- `docs/manual.md` — installation, configuration, operation, workers, protocols, recovery, deployment, and troubleshooting manual.
- `docs/voice-and-communication.md` — Android/voice integration, finalized-turn authority, streaming and configurable model topology.

## Core behavior

Every session has append-only event history and replayable state. Before every worker action, Swaag reconstructs the exact source messages from their append-only events. If that richer candidate overflows, it may reuse a source-backed summary only for the same task authority, instructions and tool contract, with current state and new observations rebuilt; otherwise it creates a fresh deficit-sized semantic history projection. Exact source lineage and the admitted derived view remain replayable. Prompt context is assembled from the current request, detailed history, model-authored projections, durable notes, environment state, scheduled wakeups, and semantically selected tool schemas. Live llama.cpp capacity and chat serialization come from the connected server: Swaag reads per-slot properties, applies the active model's chat template, verifies the model/template identity again before inference, and tokenizes the exact resulting prompt. Remote OpenAI-compatible backends are capability-discovered rather than treated as llama.cpp: model metadata and capacity come from provider responses, vLLM-style message tokenization is used when exposed, and opaque serialization or explicit fallback capacity is recorded honestly. Exact tokenizer-backed budgeting preserves the richest input that fits an operation-specific output minimum and fixed safety allowance, then uses any remaining desired output headroom. Measured overflow or observed output starvation triggers model-authored reduction and re-tokenization rather than silent truncation.

The specialized targeted-worker status operation uses an independent constrained LLM operation over deterministic liveness state and an exact durable worker-history snapshot. Full evidence is retained whenever it fits; measured overflow triggers purpose-specific hierarchical projection with exact source references. Semantic status importance stays separate from the worker heartbeat, and status reads never append to a concurrently active worker history. An optional separate communication endpoint can answer cheap questions without disturbing main inference and can semantically escalate the unchanged evidence to the main model. A mechanical failure of that optional endpoint also fails over without pretending the decision was semantic; trigger, request, result or failure, and any required main-call replay remain durable.

Repository-owned system tools are registered centrally and exposed with closed JSON schemas. They cover SWAAG state and generic host capabilities such as history, notes, prompt instructions, shared state, raw attachments, filesystem/workspace access, shell/process/terminal execution, artifacts, calculations, short waits, and durable wakeups. Domain-specific capabilities are not built-ins. External tools arrive through generic schema-driven catalogs; MCP servers can be discovered over stdio or Streamable HTTP, and only semantically selected external schemas are staged into the model context. Automated Browser (Aubro), all2text, databases, proprietary APIs, OCR, browser automation, and similar providers remain independent layer-three systems. Model-authored prompt instructions carry explicit operation scopes plus a semantic session/user persistence choice; their Layer 2 system-prompt contributor selects and injects matching exact entries into the system role while preserving source IDs, hashes, provenance, and token cost. Disabling the capability removes that automatic contribution. Exact instructions remain full fidelity whenever they fit. Only a measured overflow that cannot be recovered from another reducible source permits a per-call model-authored instruction projection; the raw stores and projection provenance remain authoritative and recoverable. Durable wakeups support human-readable relative durations and timezone-aware absolute times, survive process restarts, and are delivered exactly once as session control messages. The communication service dispatches due wakeups through the owning durable worker lifecycle; the mutually exclusive standalone dispatcher provides the same worker-aware behavior for deployments without that service.

Task callers may opt into separately compiled `visual` and `audio` response presentations. The raw verified worker result remains authoritative; relevance selection and listenable rendering are distinct semantic calls, and independent constrained evaluation rejects information loss or operational spam before a variant is exposed. No extra presentation call runs by default. For voice clients, use the verified `audio` presentation as TTS input rather than speaking the raw worker result.

A separately qualified communication/orchestrator backend may run alongside the worker backend. On Thor, the human-facing quick-response stage and the full authoritative orchestrator both use Qwen Coder; substantive workers use Qwen3.8 Q8. With `communication.fast_initial_reply=true`, a finalized ordinary message first enters the same durable orchestrator session, where a constrained fast inference may answer a fully evidenced simple question without a second full-controller call. Actual actions, inadequate evidence or missing governing context delegate the **unchanged original request** to the full controller, which alone chooses and authorizes workers and tools. The quick interface has no independent tool authority. A speech acknowledgement proves only communication acceptance, not a worker started, a tool executed or physical audio playback. Both stages use verified policy and observed worker state; committed progress streams independently of the speech consumer. For the full current contract and limitations, see `doc/infra-guideline-engineering-handover-2026-10-21.md`, `docs/voice-and-communication.md` and the preserved October fifteenth routing study.

## Installation

Create the project environment and install the package in editable mode:

```text
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

Run the agent CLI with `python -m swaag --help`. Run the benchmark CLI with `python -m swaag.benchmark --help`.

**November 20, 2026 read-only live agent source-audit and verified recovery:** See docs/evaluation/real-readonly-agent-demonstration-2026-11-20.md, docs/evaluation/real-readonly-agent-observed-metrics-2026-11-20.json and docs/evaluation/nov20-real-agent-demo-sales-handoff.md. A model-controlled developer task used real scoped read_file/list_files/calculator operations and recovered missing-file evidence, but first miscalculated and timed out; a separate corrective turn then succeeded in the same durable session. An independent tool-receipt oracle verified the corrected outcome, not first-pass success. Neither this evaluation nor its source tests establish a production voice agent, enterprise security acceptance or buyer demand.

**November 29 distinct real SWAAG source-inspection acceptance:** A separately
broker-admitted resident-Qwen multi-step developer task recovered an actual
missing-file error, inspected two real source files using the registered
non-executing Python AST tool, calculated the correct result and passed all
fourteen independent source/role/tool/final-answer checks. The different
manual-read task failed numerical accuracy and remains rejected; see
`docs/evaluation/nov29-distinct-native-ast-fidelity-oneuse.md` and
`docs/evaluation/nov29-native-reliability-distinct-oneuse.md`. Live provider-
native function-call item acceptance and general success rate remain open.

**November 20 independent evidence integrity check:** The preserved demo journal still verifies, while forged/duplicate/mismatched synthetic receipt journals are now explicitly rejected; see docs/evaluation/read-only-demo-verifier-integrity-2026-11-20.md. This does not prove first-attempt autonomy or production deployment.

**November 20 real voice no-action integration:** See `docs/evaluation/voice-noaction-verified-integration-2026-11-20.md` for checksum-grounded recorded-speech recognition, independent tool-free Qwen responses, exact reconnect playback, spoofed speaker fail-closed behavior, sample ASR errors and the canonical SWAAG authority/latency acceptance boundary. No production voice-to-TTS deployment is claimed.

**November 21 one-use source-pinned voice acceptance:** `scripts/demos/claim_fresh_voice_noaction_session.py` admits a fresh zero-tool private session exactly once after Git/config/tool-scope checks, rejecting replay, reused session roots and concurrent attempts. See the November twenty-one voice evaluation report.

**November 21 faster no-tool voice acceptance:** `scripts/demos/verify_real_voice_fast_foreground_reconnect.py` tests a fresh one-call SWAAG fast reply from real recorded Whisper speech, then actual Phonon streaming and four-WebSocket reconnect with independent Nitro/Jetson evidence. A strict fallback prevents unapproved tool execution; see the November twenty-one evaluation report.

**November 21 fresh same-turn voice acceptance:** `scripts/demos/verify_real_voice_fresh_canonical_phonon.py` preserves one genuine reviewed speech → current no-tool SWAAG question → live Phonon streaming → four-socket reconnect with an explicit quality gate. Source/evidence and production limitations are in `docs/evaluation/real-phonon-voice-staged-reconnect-2026-11-21.md`.

**November 21 source-pinned streamed Phonon acceptance:** `scripts/demos/verify_real_voice_phonon_streaming_reconnect.py` adds an independent real Jetson Whisper, prior canonical no-tools reply, actual live `VoiceSession.answer`/Phonon streaming and four-WebSocket recovery test. It is local, opt-in and still not a fresh complete physical-device release.

**November 21 real Phonon voice-reply/reconnect acceptance:** `docs/evaluation/real-phonon-voice-staged-reconnect-2026-11-21.md` describes the repeatable source-pinned local no-action script, actual speech synthesis, original input ASR, four-socket replay and accurate production limitations. Run `scripts/demos/verify_real_voice_phonon_reconnect.py` only with explicit live opt-in and after checking broker/model dependencies.

**November 29 real provider-native tool acceptance:** A separately
broker-admitted *actual resident Qwen Coder* conversation generated the first
verified provider-native calculator call, accepted its registered real tool
result, and produced a genuine matching final `assistant`/`tool` conversation.
The independent original-source oracle passed all fourteen checks; original
end-to-end wall time was about ten seconds. This capability is experimental,
explicitly opted-in and still isolated from the normal JSON-action CLI.
Current source requires an operator-private process-local model endpoint (no
published overlay URL), and each provider request independently requires both
a current Raspi resource-broker lease and its matching active owner-project
exchange model dependency. Native interrupted-final recovery is source-tested,
not yet established against a genuinely interrupted real Qwen request. See
`docs/evaluation/nov29-broker-private-original-native-function-oneuse.md`.

**Second genuine native Qwen provider-tool acceptance:** The separate
registered `python_source_structure` task used an actual read-only Python AST
file inspection, returned the independently verified declaration count and
first test name, completed in 16.51 seconds, and passed all fourteen original
source/tool/final/history acceptance checks. The previous native calculator
original also passed fourteen of fourteen. Both remain strictly scoped,
default-off experiments, not a general SWAAG reliability claim. See
`docs/evaluation/nov29-broker-native-ast-source-acceptance.md` and the distinct
calculator protocol/evidence page.

**Read-only native resume status:** `swaag history native-resume-status
<session>` verifies whether an original native tool result is uniquely complete
and no final model request was ever recorded. It never executes a model or
tool and does not modify the original session; a positive source status still
requires fresh live authorization and provider admission before resumption.

**Real Qwen native interrupted-turn recovery accepted:** A distinct new
source-pinned owner Qwen conversation completed one registered calculator tool,
was deliberately canceled before its final model request, and was completed
by a different process under a different fresh broker reservation without
repeating the original provider request or tool. The two genuine phases took
about ten and nine seconds, respectively, and the independent original-source
verifier accepted all fourteen checks. The original source history can be
reopened read-only, while uncertain already-sent model requests remain
ineligible for replay. See
`docs/evaluation/nov29-broker-native-cancel-and-reconnect-original.md`;
this is one strictly bounded trial, not general autonomous recovery proof.

**Experimental sequential provider-native source inspection:** A separately
broker-gated adapter now preserves two actual registered Python AST source
reads, their distinct original model-generated function-call IDs, and a final
assistant response in one durable conversation. The default one-tool tool-ID
boundary remains strict. See
`docs/evaluation/nov29-native-broker-sequential-source-two-step.md` for the
one-use exact-source real Qwen challenge, independent verifier and limitations;
passing local HTTP tests alone does not prove the real model's two-step output.
The source-only controller also records a deterministic strict-JSON final-answer
evaluator: two file-bound counts and first test names plus their sum must match
the exact registered tool results. Swapped facts, malformed JSON or missing
fields cannot become successful turns or trigger a model retry.

**Distinct real Qwen two-source acceptance scenario:**
`docs/evaluation/nov29-separate-native-two-source-B-original.md` specifies a
second original with a different user task and source-file pair from the prior
busy-slot-denied one. Fixed separate one-use identity, original Git AST oracle
and no-replay evidence remain mandatory. Local HTTP tests are not actual
resident-model acceptance.

**Native multi-tool provider batch research:**
`docs/evaluation/nov29-native-two-source-batch-C.md` documents a separate
explicitly broker-gated path for the actual Qwen behavior of generating two
registered read-only source function calls in one original response. The
controller preserves both original provider IDs and verifies the two real
read results before a final answer; it never replays a denied old request.
Independent original Git/tool/JSON and actual permissioned file-read text
verification remains necessary before any claim of real Qwen batch acceptance.
On native batch recovery, SWAAG also reparses the two bounded original
permissioned file-read texts and cross-checks AST counts and declarations
against each original registered tool result before allowing a final POST.
Before any two-file batch execution it now checks BOTH requested physical
files for existence, workspace authority, size and distinct filesystem
identity, avoiding predictable partial reads; separately verifies the exact
native token budget before each model POST. Rejected batch preflights now
leave a durable source-linked denial, distinct from model or execution errors,
and are explicitly non-replayable in the read-only recovery status.
For a completed native batch with an as-yet unsent final model request, the
read-only CLI `swaag history native-batch-resume-status <session>` checks source
eligibility; it neither admits nor sends any model request.

**Another independent native-batch task:**
`docs/evaluation/nov29-native-batch-distinct-D-original.md` specifies a
fresh, fixed and source-verified two-tool Qwen task using authority/history
test files, not the earlier rejected or refused model requests. An original
resident-model result is accepted only after its separate source oracle passes.

**Fresh context/orchestrator native batch trial:** The same source-backed
read-only two-tool controller has a separately frozen, one-use original E for
a pair of context-budget and orchestrator-control regression files. See the
E section of `docs/evaluation/nov29-native-two-source-batch-C.md`. No earlier
denied provider request may be replayed or counted as a new real success.

**Source-verified real Qwen-native two-tool demonstration:**
`docs/evaluation/nov29-real-qwen-native-two-source-E-verified.md` records the
original fixed source and model, two real registered source reads, correct
native role/tool IDs and final JSON, independent 14/14 original checks,
18.085-second task duration and the precise limits of this single success.
It does not authorize replay of the completed original.

**Durable worker recovery after an uncertain model request:**
`docs/evaluation/nov29-worker-original-inference-no-replay.md` documents a
reproduced fail-closed worker resume correction. An unresolved original model
POST cannot be implicitly replayed by worker resume, control dispatch, or a
queued supervisor re-entry; a source-verified *before-send* refusal remains
eligible for a separately authorized retry.

**Controlled native two-tool cancellation and recovery:**
`docs/evaluation/nov29-native-batch-F-cross-process-cancellation.md` defines
a separately source-pinned, one-use native batch F task. Its first process
must stop after two real read-only source tools, and a new authorized process
can send only the never-sent final answer. The original source, broker leases,
provider IDs and immutable journal are independently verified. A genuine
resident Qwen interrupted two-tool run with a separate-process final-only
continuation passed all eighteen independent original source checks; local
fake-provider tests alone would not establish this real-model result.

## Validation

Before starting a SWAAG session, diagnose the **actual selected Python
interpreter** without importing the agent, contacting a model or modifying a
history database:

    .venv/bin/python scripts/check_swaag_environment.py --json

This independently checks the currently declared Python three point eleven
syntax minimum, the required SQLite version at least 3.51.3, and the installed
OpenTelemetry context module. It distinguishes an old environment from an
actual syntax failure and runs even when normal SWAAG imports are unavailable.
A compatible environment does **not** prove the model server, durable history,
or agent task quality; the installed-package and live acceptance checks remain
separate. Use the exact runtime intended for the agent, not arbitrary system
`python3`.

Before declaring a deployed runtime current, run the read-only, host-independent package and SQLite preflight:

    python3 scripts/verify-installed-package.py --repo /data/src/github/swaag --venv /data/var/swaag/venv

This compares on-disk source and **actual installed site-packages**, and
rejects stale installations. Never pass `--installed` pointing at the source
tree, its parent, or a child: the preflight explicitly refuses those false
source-to-self comparisons. An explicit `--installed` override is for
isolated/offline file-comparison tests only; it **skips actual runtime SQLite
qualification** and must not be called deployment acceptance. The proper
release gate specifies the target `--venv` without an installed-root override,
then independently tests imports and the CLI with that interpreter in an
isolated working directory. It does not validate code already loaded by a
running service; see docs/installed-package-preflight-2026-10-22.md for
interpretation and safe release conditions.

The authoritative deterministic regression command is:

```text
.venv/bin/python -m pytest -q
```

The full model benchmark is:

```text
.venv/bin/python -m swaag.benchmark run --clean --output /data/var/swaag/benchmarks/<run>/output --json
```

Live context-position diagnostics are resumable and use the connected server's active chat template:

```text
.venv/bin/python -m swaag.benchmark context-order --output /data/var/swaag/benchmarks/context-order.json
.venv/bin/python -m swaag.benchmark context-layout --output /data/var/swaag/benchmarks/context-layout.json
```

Live tool and attachment-context experiments retain complete run histories and verification evidence:

```text
.venv/bin/python -m swaag.benchmark tool-strategy --output /data/var/swaag/benchmarks/tool-strategy
.venv/bin/python -m swaag.benchmark attachment-context --output /data/var/swaag/benchmarks/attachment-context
```

Repeated live compaction checks are resumable and preserve a checkpoint after every cycle:

```text
.venv/bin/python -m swaag.benchmark compaction-preservation --cycles 3 --output /data/var/swaag/benchmarks/compaction-preservation.json
```

The scoped-instruction benchmarks exercise persistence/self-repair and measure strict simultaneous-constraint following through the production agent loop:

```text
.venv/bin/python -m swaag.benchmark prompt-instructions --output /data/var/swaag/benchmarks/prompt-instructions
.venv/bin/python -m swaag.benchmark note-behavior --output /data/var/swaag/benchmarks/note-behavior
.venv/bin/python -m swaag.benchmark instruction-following --output /data/var/swaag/benchmarks/instruction-following
```

Runtime state belongs under `/data/var`; source code belongs under `/data/src`.

## Documentation

Start with `docs/manual.md` for the operational manual. The remaining files under `docs/` are focused design contracts, protocol references, research, benchmark evidence, security guidance, and the implementation TODO. `docs/voice-and-communication.md` is the deployment guide for Android voice clients and concurrent two-model communication.

## Observability

Swaag instruments protocol requests, agent invocations, logical model operations, tool executions, token usage, context budgets, semantic-reduction counts/targets, and durable compaction frequency with current OpenTelemetry HTTP and GenAI conventions. MCP/AG-UI/A2A HTTP and Open WebUI/local adapter requests extract bounded W3C trace context, executor-backed workers retain that context, and every model-backend request receives the active `traceparent`/`tracestate`. External request/context IDs and durable worker/session/run/model-call/tool-call IDs provide mechanical correlation without copying semantic content or arbitrary baggage into telemetry. Library use remains inert unless its host configures an SDK provider. The long-running `communication serve` host configures batched OTLP/HTTP traces and periodic metrics when standard `OTEL_EXPORTER_OTLP_ENDPOINT` (or a signal-specific endpoint) is present; `OTEL_SERVICE_NAME`, `OTEL_METRIC_EXPORT_INTERVAL`, sampling, headers, certificates, and timeouts retain their standard OpenTelemetry meanings. Durable append-only Swaag history remains the replay authority rather than telemetry.

On the Jetson host, `scripts/install-otelcol-contrib.sh` installs the checksum-pinned official Linux ARM64 Collector under `/data/var/swaag/otelcol-contrib`. The repo-backed Collector configuration in `deploy/otelcol-contrib.yaml` accepts OTLP/HTTP only on `127.0.0.1:13501`, exposes health only on `127.0.0.1:13502`, and writes bounded rotating trace and metric OTLP JSON evidence under `/data/var/swaag/telemetry`. Separate signal exporters prevent one file writer from racing another signal during Collector shutdown. These sinks are operational evidence only; they never replace append-only execution history.

Model calls also pass through a durable backend-neutral admission lifecycle. Live llama.cpp capacity comes from `/props` `total_slots`; communication/control calls receive higher mechanical priority, queue aging prevents worker starvation, and every release/retry/cancellation/supersession remains inspectable independently of the transport backend.

Durable prompt records include the exact rendered-prompt hash and SHA-256 versions for the active server prompt protocol, rendered system instruction, and canonical template files used by each operation. Recorded replay cassettes retain the exact server-rendered prompt separately from model completions, so offline replay neither contacts a server nor guesses a model-family wrapper. This makes prompt behavior inspectable across action, compaction, projection, completion, structured-output, capability, and communication calls without placing semantic prompt content in operational telemetry.

Protocol conformance dependencies remain outside the Python runtime. Repo-backed probes exercise pinned MCP 2026-07-28 discovery/list/call over stdio and stateless Streamable HTTP, official A2A 1.0 card/list/get/cancel/subscription decoding, and the official AG-UI `HttpAgent` POST/SSE lifecycle. Their exact SDKs install under `/data/var/swaag/protocol-conformance`; none become Python runtime dependencies. MCP remains a replaceable capability boundary rather than Swaag's task protocol. Its HTTP binding is disabled by default; `mcp.enabled=true` plus `mcp.transport="streamable_http"` or `"both"` exposes `/mcp` only through the loopback-only communication service.

Question lifecycle and explicitly authorized idle work are documented in [questions-and-background-work.md](docs/questions-and-background-work.md). Background dispatch is disabled by default.

## Staged source discovery

In single-responsibility mode, five consecutive capability-loading decisions without any concrete task-tool action terminate the turn as incomplete. This prevents a model from evading the duplicate-schema guard by continually selecting different, irrelevant tools. The limit resets after a concrete task-tool action; it does not authorize an unrequested tool or manufacture completion.

With the default `tools.staged_discovery=true`, a new action receives an explicit workspace source reference, not a recursively collected file inventory. The model decides whether to call `list_files`, read a known path, search, or answer from the supplied evidence. Tool discovery exposes exact identities and descriptions; usage guidance and schemas accompany selected tools. Required source contents and observed tool results remain exact when they fit, even for a one-word answer. No input is removed based on the expected answer length. Set staged discovery to false only when the caller deliberately wants all tool schemas and the automatic full inventory.

Independent backend/orchestrator supervision and explicit finite/continuous progress are documented in [supervision-and-progress.md](docs/supervision-and-progress.md). The orchestrator receives a complete, revisable cross-worker question inventory; these capabilities run inside the foreground program.
