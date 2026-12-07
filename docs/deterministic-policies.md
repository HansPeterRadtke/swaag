# Deterministic policy audit

Swaag uses deterministic code only for exact facts, hard constraints, bounded
execution, and verification. A numerical limit may reject, defer, or require a
new semantic call; it must not decide relevance, intent, priority of meaning, or
task completion. This document records the remaining production policies and
why they stay mechanical.

## Context and model transport

- Model/server context capacity, tokenizer counts, serialized prompt ranges,
  structured-schema floors, output minima, fixed exact-count safety, and
  conservative estimator safety are measurable admission facts.
- Desired output budgets are maxima, not input quotas. A backend-reported
  output-limit finish reason raises the operation minimum and reconstructs the
  call. Only measured overflow may trigger semantic reduction.
- An explicitly configured first structured-action desired output limit can
  reduce the allowance for unproductive long JSON generation without dropping
  any semantic input. It is off by default, never overrides the schema/output
  minimum, and does not restrict unrelated user-facing responses. Actual
  output-limit exhaustion can request more capacity separately; a smaller
  limit never establishes task completion by itself.
- Reduction rounds and semantic-call budgets bound resource use. Python computes
  the token deficit and validates the result; an LLM decides what meaning can be
  reduced. Exhaustion fails explicitly instead of dropping source material.
- Retry counts, connect/token timeouts, and backoff limit transport failure.
  They never convert a failed call into a semantic answer.
- The absolute **model generation** wall deadline is a separate failure from
  backend connectivity. Its incomplete response is never converted to an
  action, and it is not automatically retried as a temporary model outage:
  that HTTP request may already have begun inference. A bounded pre-dispatch
  idle-slot admission refusal, by contrast, records that no model HTTP
  request was actually sent. Both exact effect boundaries remain durable.
  A wall deadline before response headers leaves HTTP dispatch unknown.
  Local deadline/elapsed times, observed fragments and provider-reported
  usage (if any) describe the failed attempt; neither missing progress nor
  an elapsed deadline proves provider inactivity or slot release.
  Booked transport phase times and a separate pre-shutdown deadline snapshot
  describe only local milestones. An absent connection observation or a local
  request-method return does not establish provider receipt or absence; the
  existing original-request no-replay fence remains unchanged.
- Per-turn action limits and counts of identical observed tool errors or rejected
  completion verdicts prevent infinite repeated inference. These limits stop
  with a truthful **incomplete** user-visible response; they never declare
  success, substitute another filesystem target or invent the missing evidence.
- Live backend identity, chat-template identity, cache keys, and exact replay
  matches are integrity facts. Missing exact replay data blocks a cached run
  rather than selecting a substitute answer.

## History and storage

- Event sequence, hashes, timestamps, source ranges, content hashes, archive
  boundaries, and projection locators are append-only provenance.
- Storage, upload, and read-chunk limits protect resources. Oversized writes fail
  closed; bounded reads return offsets and completion flags; bounded tool/browser
  previews and external-process/provider errors retain integrity-linked raw
  artifacts before their reduced display text is recorded.
- History compaction partitions exact contiguous source regions mechanically,
  then a model ranks their semantic criticality without using age as relevance.
  Protected regions cannot be crossed by composed candidates. Python measures
  deficit/recovery; the model chooses retained meaning and exact source units.
- Reusing a derived history view requires measured raw overflow, exact
  source/projection provenance and unchanged task/authority/policy/tool identity.
  Current state and new observations remain fresh. A changed key or unknown
  legacy summary restores authoritative sources; source events are never deleted.
- Current-status lookup is an explicit retrieval contract. Its default returns
  the latest exact status event with count/range/hash and full-history recovery;
  include_history=true returns every exact status. Event order identifies the
  latest report, not its truth or the semantic relevance of older reports.
- Completion evidence separates harness policy audit records and saved model
  transport/compilation envelopes from canonical task observations using their
  explicit schemas and provenance. These records have exact session/sequence/hash
  references instead of reactivating stored instructions or unaccepted drafts.
  Current scoped instructions, user messages, selected actions and actual tool
  observations remain available. The model can request any advertised exact audit
  source; recovery verifies its session, event integrity, hash and size. This
  boundary does not inspect the meaning of the user's language or discard history.
- Historical token/accounting/scheduling events use an explicit schema list and
  one integrity-checked range source in completion context. This groups mechanical
  telemetry without filtering user meaning or changing canonical task observations.
  Exact re-expansion checks session, range, per-event integrity and the bundle hash,
  size, count and boundary references; raw history remains unchanged.
- Search result counts and protocol cursors are caller-visible retrieval bounds,
  not context-selection policy. Raw events remain addressable through exact
  windows, archive retrieval, artifacts, or another model-selected search.
  Workspace search pages likewise expose stable start/next indexes and completion
  rather than making a bounded first page look exhaustive.

## Tools, permissions, and verification

- Enabled-tool lists, side-effect/stateful switches, path roots, write allowlists,
  schemas, preflight hashes, process ownership, and command timeouts are hard
  authorization or execution constraints.
- Tool availability is a measured capability fact. The LLM selects capabilities
  semantically from the compact index; Python does not route by keywords, MIME
  type, task ID, or fixture shape.
- Production work has no arbitrary total action/tool-call or repeated-identical-action cutoff. Legitimate long or continuous work remains cancelable and observable. Finite action/tool/repetition limits belong to benchmark/evaluation guards that own a finite task boundary; mechanically bounded queues, schemas, single-operation timeouts where justified, and validation-recovery limits remain production resource/protocol controls.
- Exit codes, persisted file hashes, diffs, schema validation, and executable
  tests are evidence. They constrain independent semantic completion evaluation
  but do not synthesize a final answer.
- A model's structured completion output must obey its own declared contract:
  `complete=true` cannot coexist with a nonempty `remaining_work` array.
  Contradictions fail closed with the exact original output preserved and an
  evidence-reassessment request; a model is never credited as complete merely
  because a list item says "No remaining work". A consistent output is **not**
  automatically a true or independently verified outcome. Exact code-derived
  counts belong to explicitly model-selected, permission-checked source tools;
  Python does not infer user intent or declaration relevance from keywords.

## Workers and inference

- Worker states, event order, control snapshots, run ownership, wakeup due times,
  process liveness, and heartbeat age are mechanical facts.
- A control arriving after an LLM snapshot invalidates stale uncommitted work;
  completed tool evidence remains durable. The next LLM call interprets and
  reconciles controls in exact arrival order.
- Inference admission uses discovered slot capacity. Control/status traffic has
  a mechanical latency priority while queue aging prevents starvation; neither
  value represents semantic task importance.
- Cancellation releases transport work. Unsupported true suspension is never
  claimed: an unchanged request is reconstructed and replayed exactly, while a
  changed source snapshot supersedes it.
- Foreground worker-control retries derive receipt identity from exact originating
  user event records and the resolved target session. Returning the first durable
  receipt prevents duplicate delivery of that same instruction. A new event,
  additional correction or different target remains distinct; unprovenanced
  direct controls retain their existing identity behavior. This is protocol
  idempotency, not a judgment that two differently worded requests mean the same
  thing, and it does not suppress repeated read-only observations.
- Continuous completion mode is an explicit caller contract. Normal completion,
  blocking-question criticality, status meaning, and escalation remain LLM
  decisions under closed schemas.

## Protocols and presentation

- JSON/schema validation, protocol versions, cache TTLs, cursor bounds, IDs,
  transport locality, and deterministic lifecycle mappings enforce wire
  contracts. Adapters project canonical task/history state and do not own it.
- The ordinary first finalized foreground action requires a nonempty
  assistant_message, even when handing work to tools. Empty drafts enter bounded
  validation repair before tool effects. Successful receipts precede progress
  delivery; failed and superseded drafts are withheld. This checks message
  presence and execution ordering, not truth, style, intent or semantic quality.
  Worker, explicit-silent and experimental tool-only contracts are unchanged.
- Completion-review scope follows the known operation role. Reviewer output
  remains model-authored advice subordinate to original user authority and exact
  observations. No string matcher decides whether an utterance is a quotation or
  an action; the model interprets the complete message. A rejected candidate still
  requires renewed evaluation after reconciliation.
- Caller-declared structured-output bindings may fill only mechanical fields such
  as IDs, timestamps, and lifecycle state. Semantic fields come from a centrally
  compiled LLM operation.
- Visual relevance and optional audio rendering are separate LLM operations.
  Deterministic code validates source preservation and exposes the raw verified
  worker result; it does not remove details because of field names or formatting.

## Audit rule

Any new deterministic branch that inspects natural-language content, domain field
names, task metadata, expected answers, benchmark fixtures, or source-string
patterns is presumed semantic and must be removed or justified by a hard protocol,
security, integrity, or resource invariant. Tests and benchmark traces should prove
the boundary rather than encode fixture-specific repairs.

## Semantic repetition boundary

Deterministic runtime policy may reject malformed schemas, invalid tool arguments, unavailable capabilities, authorization failures, stale context snapshots, exhausted resource budgets, or other mechanically provable protocol violations. It must not reject a successful external observation merely because the same tool name and arguments appeared previously. External state can change independently of Swaag, so usefulness or redundancy of a repeated observation is a semantic decision for the model.

Finite evaluation loops are different: a benchmark owns its task oracle and may define task-specific action, tool-call, wall-clock, or repeated-call cutoffs. Those limits terminate and score the benchmark seed; they do not alter production AgentConfig semantics.

`runtime.max_validation_recovery_cycles` is a protocol-recovery limit for repeated **validation failures before an action executes**. It is not duplicate-action detection. The legacy `runtime.max_repeated_action_occurrences` config key is migrated to this canonical name for compatibility.
