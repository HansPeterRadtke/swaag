# Security and permission boundaries

Swaag treats model output, user-provided attachments, retrieved pages, and tool output as untrusted semantic data. Prompts can guide model behavior, but prompts are not an authorization mechanism. Deterministic code validates schemas, checks the enabled tool set and effective tool kind again at dispatch, enforces filesystem boundaries, and verifies durable identities and content hashes.

## Deployment boundary

The raw communication service remains mechanically loopback-only; wildcard, LAN, VPN, DNS, and public binds are rejected. Protocol-specific authenticated exposure is layered on top of that local boundary. A2A bearer protection is optional and, when enabled, resolves the bearer credential only from the configured secret environment-variable name; literal bearer secrets in TOML/config overlays are rejected. Open WebUI artifact URLs are independently HMAC signed. Non-local deployment terminates TLS at a reverse proxy and forwards only the authenticated protocol routes rather than exposing the plaintext listener.

MCP Streamable HTTP is separately disabled unless `mcp.enabled` selects `streamable_http` or `both`. Its single `/mcp` endpoint accepts POST only, rejects non-loopback browser origins before reading the body, requires both response media types, bounds the body, and verifies protocol version, method, name, and declared primitive routing headers against the parsed request before dispatch. It does not mint protocol sessions. These checks reduce local DNS-rebinding and confused-deputy risk but do not authenticate another same-host process.

Runtime state belongs under the configured sessions root. Session-scoped filesystem identifiers accept only bounded ASCII storage IDs, and their resolved paths must remain below that root. This check covers active history, archived shards, exact artifacts, and persistent terminals. User-facing session names remain data and are never interpreted as paths. Attachment and artifact locators are integrity-checked before reads.

## History reconstruction boundary

Direct and reverse history reads validate the selected index rows against the canonical event identities, including exact receipt-filter membership and sequence boundaries. A missing, altered, or unexpected selected row fails closed instead of silently substituting index contents for the original conversation. Warm reads retain compact, bounded identity metadata; oversized cold range scans can spill sequence/hash references to temporary storage without copying event payloads into that spill. Archived reads verify the stored chain and count under the archive's existing trust boundary. The ordinary archive reader now binds a catalog
entry to its exact configured archive directory, UTC archive month, and
session storage identifier. It refuses redirected catalog/shard locations,
symlinked archive directories and nonregular or multiply linked database
files before opening them. The shard connection uses a literal escaped
read-only URI, rechecks quarantine and locator at entry, and refuses foreign
session rows. This corrects static locator substitution, not arbitrary
concurrent hostile filesystem changes or coherent rewriting of canonical
archives and their indexes.

Full-text history search uses its index to propose candidates, but checks their canonical identities and payloads before serving them. Mixed-session or noncontiguous canonical records are rejected before indexing. Search ranking and completeness still depend on the search index; this is not a proof that every relevant result is found.

Before appending, a writer must match the verified canonical tail sequence and hash, the SQL tail identity and cursor, and the original source stamp under the cooperating writer lock. A stale snapshot after a history revision, an inconsistent tail index, or a concurrent source change cannot authorize an append. Cold identity verification shares the cooperating append lock, refreshes the source stamp after acquiring that lock, and streams missing index rows into one transaction; ordinary validated local appends keep compact tail metadata without rescanning the entire journal. An existing coherent cached snapshot may remain bounded to its earlier tail, while a cold scan observes a newly committed coherent tail. This does not authorize rewriting canonical history or promise atomicity against uncoordinated external file mutations.

A persisted reconstruction checkpoint is a derived cache, not independent authority. It is reused only when its digest and canonical source stamp match a state verified within the current process. Otherwise reconstruction returns to the canonical history. These checks do not constitute protection against a malicious account that can coherently rewrite the canonical originals themselves, nor do they implement selective erasure of every derived copy.

## Capability boundary

- `tools.enabled` is the capability allowlist. Discovery never grants a capability that dispatch would reject.
- `allow_stateful_tools` and `allow_side_effect_tools` are independent mechanical gates, rechecked against the validated operation's effective kind.
- `edit_text` and `write_file` additionally require `editor.allow_writes`; both stay inside configured project/workspace roots and honor an exact resolved-path allowlist when configured. The separate `agent_workspace` capability is not a project write bypass: it is bound to the configurable agent-owned data root and cannot address project paths.
- Side-effect tools with a deterministic effect verifier are checked after their history-backed writes are committed and before a successful tool result is exposed. Failed verification is durable failure evidence and the action loop cannot treat the call as successful.
- Read and write path checks resolve symlinks before comparing roots. Runtime-owned session/cache snapshots are excluded from ordinary workspace discovery.
- Raw attachments are stored without automatic parsing. SWAAG provides bounded raw reads only; domain-specific parsing/conversion belongs to external tools or explicitly enabled shell execution, so parser/provider isolation is owned by that external deployment boundary.
- MCP, A2A, AG-UI, Open WebUI, and direct task calls are adapters. They do not bypass registry, worker, attachment, or history checks.

## Deliberately powerful tools

Enabling project-facing `shell_command` or creating/sending a persistent `terminal` grants arbitrary command execution with the Swaag service account's operating-system permissions. Workspace read roots, editor write allowlists, and attachment limits do **not** sandbox those project-facing capabilities. For general calculations, doability tests, private notes and experiments that should not touch the user repository, use `agent_workspace`: it executes ordinary Python/shell work inside a bubblewrap mount/network sandbox rooted at `agent_data.root`, with no host-project or `/etc` visibility and no network. Its `pip_install` operation is separately classified as a side effect and deliberately enables network only for that explicit installation step.

External MCP servers, browser automation, attachment converters, databases, and other layer-three providers have their own dependency, network, credential, parser, and privilege attack surfaces. Their results are evidence, not trusted instructions. Local stdio servers inherit their configured process account/environment; remote Streamable HTTP servers require their own TLS/authentication boundary. Secrets required by providers must remain in the provider/connector environment and must not be copied into model prompts or durable semantic events.

## Audited residual risks

- The localhost transport authenticates by OS/network locality only; same-host callers that can reach the port are trusted clients.
- The service account and repository contents share one trust domain unless deployment adds stronger OS isolation.
- Time-of-check/time-of-use races against a concurrently malicious same-account process cannot be eliminated by path normalization alone.
- Parsing hostile complex inputs is an external-tool concern; use provider-specific sandboxing and least privilege where those inputs are untrusted.
- Optional Open WebUI text-artifact serving exists only behind signed, expiring, worker/session/artifact-scoped URLs. The loopback listener re-verifies artifact size/hash/path ownership, compares HMACs in constant time, returns private/no-store + nosniff + attachment-disposition headers, and never exposes internal filesystem paths. Non-loopback advertised artifact URLs require HTTPS and the signing key is read from a named environment variable.

These are explicit deployment constraints, not semantic decisions delegated to a model.

### Deletion-aware derived stores and restore admission

The internal embedding exclusion primitive records exact session/sequence pairs
and removes their derived vectors and text digests in one SQLite transaction.
Future indexing of those identities, including delayed provider results and
rebuilds from stale history, is fenced at the write boundary. A terminal
orchestrator operation can have its request, content digest and result retired
while retaining its exact operation identity and original outcome; duplicates,
reactivation and late completion cannot restore the retired payload or replay
the effect. SQL triggers also fence ordinary older application writers.
A completed operation is immutable through the ordinary execution API;
reconciling a previously unknown outcome requires a distinct reviewed path.

The offline history-privacy fence captures only excluded event identities and
retired terminal operation identities/outcomes from these two stores. A restore
candidate can be checked against an independently retained current fence:
missing markers, changed terminal outcomes, residual payloads and missing
write guards fail admission. Do not treat a manifest recovered from the same
old snapshot as current authority. The caller must quiesce the relevant
writers while capturing or checking a restore candidate. The three
deletion-aware SQLite stores require a bounded, closed, direct regular-file
snapshot with no hard links or SQLite sidecars (even empty ones). Verification
opens each file immutable/read-only, checks the exact supported schema and
write fences against fresh in-memory migrations, checks page extent and
integrity, and runs the history FTS integrity check only on an in-memory copy.
Unsupported schemas, extra tables/columns/views, appended data and changes
observed during verification are refused, not repaired. The size limit is
192 MiB per store. This is not a cross-store atomicity or erasure guarantee;
the caller remains responsible for complete authorized snapshot capture.
These primitives are
not exposed as an agent tool or user deletion command, do not erase canonical
history, summaries, other derivatives, external provider copies, or backups,
and are not yet integrated into every restore workflow. An already in-flight
embedding request cannot be recalled here. Application-level SQLite removal
does not establish physical erasure of pages, WAL frames, backups or storage
media. The full authorized deletion lifecycle is not yet implemented.

### Bounded offline canonical deletion candidates (not live deletion)

A separate internal compiler now accepts a fully verified, quiescent
single-session event sequence and an externally reviewed exact hash-bound
disposition for every original event. Explicitly selected visible messages
and explicitly identified dependent events become content-free
`history_entry_deleted` gaps; other event identities and payload/metadata
remain exact, with a recalculated chain. Retaining recognized stale
references, exact selected message text or its digest, or later unreviewed history
projections fails closed. Selecting additional visible messages must be
explicit. This is a conservative structural check, not proof of semantic
or cross-session dependency closure; the compiler does not authorize or
perform actual user deletion. It currently admits only one bounded staging
generation (at most 20,000 events and 64 MiB of canonical JSONL). These are
fixed safety bounds of this provisional in-memory format; increasing them
requires an independently qualified streaming implementation, not a
production tuning override.

Staging creates a new private root exclusively, writes and synchronizes a
content-free manifest before publishing a complete journal, and never
overwrites an existing root. Admission requires the exact canonical JSONL and manifest encodings, including rejection of discarded duplicate JSON fields that could retain erased raw bytes. Ordinary writers cannot create deletion gaps.
HistoryStore permits exact read/search of a locally consistent candidate
but blocks state reconstruction, receipt recovery, controls and normal
writes into the quarantined root. History analysis returns a deterministic
uncertainty notice instead of sending missing-history questions to a
model. Semantic embedding indexing is disabled there. A candidate copied
without its quarantine marker is not an executable history. The caller
must retain the resulting generation fence independently and use it to
verify a proposed artifact; a self-consistent manifest from the same
snapshot is not independent freshness evidence.

This staging workflow does **not** replace the original journal or remove
its real copies, does not support activation/restore of a staged session,
and does not certify deletion of existing projections, caches, controls,
worker histories, attachments, archives or backups. The ordinary archive
writer rejects candidate gaps. There is deliberately no model tool or
public deletion CLI. The tests use disposable originals and staging roots
only. Complete authorization, dependency closure, interruption-safe
multi-store transition, physical residual-copy verification, and
post-deletion executable context semantics remain separate acceptance work.

### Reuse of objective-specific stored projections

Tool-result and runtime-context projection reuse goes through the verified
reverse history reader for both active and archived sources. A lookup checks
canonical membership and payload integrity before evaluating objective, source
identity and token bounds. A missing, retyped or modified newer projection
cannot silently cause an older record to be reused. Warm lookups filter event
types before decoding unrelated large payloads and close the read iterator
even on an early match. This protects the retrieval of recorded projections;
it does not certify their semantic correctness or replace the separate
source and deletion-authority checks.

### Terminal control receipt retirement

A separate internal deletion-coordinator component retires the content of
a processed or canceled control while preserving its exact receipt and
session identity, terminal outcome and original acceptance timestamps. A
processed flag alone is insufficient: the component verifies the original
canonical acceptance evidence before retirement. A canceled receipt cannot
subsequently become processed through a delayed acknowledgement. Repeated
processing acknowledgements preserve the original terminal timestamp. Cancellation and canonical acceptance share the same control lock. A pending queue flag cannot authorize cancellation when the original journal already contains acceptance evidence; reconciliation is required.

The control mutation lock is now stable outside the removable active
history directory, at `.session-control-locks/<session_id>`. Ordinary
journal and active-run writers share this fence with receipt ingress and
archive. An archive refuses a new unaccepted pending receipt, and a
late writer cannot use an archived identity to create a fresh session.
An already accepted but unacknowledged original may remain pending
for independent reconciliation; this does not authorize replay. Do not
remove stable lock files while any cooperating writer might exist or
run mixed old/new implementations against the same active store.

The bounded read-only original snapshot reviewer accounts for this
specific empty private lock metadata only for its exact single reviewed
session; foreign entries, links, nonempty content and unsafe mode/ownership
remain refusals. The lock is not history content, not copied into a staged
candidate, and not proof of quiescence, deletion authorization or complete
erasure. The original source and existing separate restore/retirement
guards remain required.

The caller must independently verify authorization, copy closure and
quiescence of all consumers. Cooperating session execution and control
locks fence retirement against ordinary writers. The immutable SQL marker
is committed before removing recognized, exact owned inbox and processed
file projections. If cleanup is interrupted, the retired identity still
refuses duplicate submission, acknowledgement and receipt-specific recovery;
the same reviewed request can reconcile the remaining legacy copies. Unsafe,
conflicting, multiply linked or unsupported file projections fail closed.
The legacy JSON reader has a fixed provisional 16 MiB safety envelope;
larger records require qualified handling, not truncation. No real history
is deleted by these tests.

An independent control retirement manifest checks the durable receipt rows,
write fences and absence of both known file projections before offline
restore admission. It must be used together with the canonical and other
derivative fences, from a current trusted source outside the candidate.
It does not certify canonical deletion, every controlled copy, physical
erasure, live restore activation or resumption of a partially retired
session. Existing in-memory consumers and cross-store copies must be
quiesced and handled by the future full deletion coordinator.

### Combined offline deletion candidate admission

The bounded single-session bundle component stages a new quarantined
canonical generation and fresh SQLite stores from an independently reviewed
canonical fence and exact reviewed terminal receipt inventory. It does not
copy an original database. Every original control/operation disposition
must be reviewed by the caller. The original v1 manifest represents only
retired receipts. The v2 format additionally commits to every explicitly
retained unrelated terminal row using its exact original-row digest; its raw
payload is passed separately for staging, not placed in the manifest. The
existing original remains untouched. Retirement preserves receipt identity,
terminal outcome, cancellation state and original timestamps without
retaining its old payload or content digest. All canonical gap sequences
receive immutable embedding exclusions, with no vectors or old embedding
cursor carried into the candidate. Another session, pending receipts and
retained typed question-revision controls remain unsupported.

The verifier requires the independent combined fence, compares every raw
canonical event/index/FTS row and exact cursor, validates the complete
supported SQLite schema and retirement write fences, checks database and
FTS integrity (the FTS command runs on an in-memory copy), and compares all
terminal receipt metadata and the exact retained row commitments, including
raw JSON encodings. For v2 it also checks the surviving exact canonical
acceptance event for each retained processed control, no orphan or duplicate
acceptance, and the known operation-to-control payload and disposition
relationships. These checks occur before creating a candidate and again at
read-only admission; an internally inconsistent independently supplied row
commitment cannot override them. The all-retired v1 inventory interface
remains compatible and requires its separate original-source review.
It refuses extra root/session files, legacy
projections, SQLite sidecars, symlinks, hardlinks, mixed-session stores and
missing or conflicting rows rather than repairing them during admission.
The candidate is a closed quiescent snapshot, with bounded journal, receipt
and database sizes. Source files are opened read-only and unchanged stamps
are checked before/after. This is a logical-storage check, not an adversarial
concurrent writer protocol, a physical erasure certificate, full semantic
copy closure, or executable restore. An independently supplied complete
reviewed receipt inventory is still required; an internally consistent
candidate cannot prove that the reviewer omitted no original receipts.
Other derivative stores, cross-session closure, backup retirement, trusted
generation transition and resumption remain outside this format. Ordinary
operation-ledger and embedding-index connections refuse roots carrying the
deletion candidate marker, including its symlink presence. No ordinary
execution or new embedding inference is authorized by staging.

### Source-bound original receipt review

The separate bounded original-review compiler verifies a closed,
quiescent single-session snapshot before producing a combined candidate.
Each original event and every row of the control and operation ledgers
requires an exact caller-reviewed disposition, bound to its original
identity and content. Digests of retired original rows are transient
review input only; they must not be stored in a post-deletion fence.
Explicitly retained unrelated rows have their own exact digest commitments.
The all-retired v1 compiler still refuses retain dispositions. The mixed
compiler requires every retained processed control's original acceptance to
survive, and the linked operation and control dispositions to agree. Known
retired message text, original-row and payload digests, recognized retired
source event references, and typed receipt references are checked against
surviving canonical events and retained ledger payloads. Raw JSON and
decoded values are checked, with duplicate fields and nonfinite numbers
rejected. Retained control authority items must be structurally valid and
refer to the reviewed session. These are conservative known-copy checks,
not semantic inference. The compiler refuses omitted, extra, duplicate,
stale, pending, mixed-session and unsupported receipts instead of silently
dropping them.

The original index must exactly match the canonical journal. Processed
controls require exact original acceptance evidence that agrees with their
retain or retire disposition; canceled controls must not have acceptance evidence. Completed
operations require their exact linked processed control and recorded
result. An unverified receipt is not evidence that external effects were
completed or undone. Exact recognized legacy projections are verified
against the reviewed original row; an orphan/conflicting projection is
not ignored. Other root stores, foreign sessions, nonempty archives,
prior-generation exclusions and unclosed SQLite sidecars fail closed.

This is an isolated source-review component, not a way to acquire a live
snapshot, infer owner authorization, prove semantic dependency closure,
retire original files, or activate a candidate. The original is never
mutated. Explicit unrelated terminal rows can now be preserved exactly
in this bounded first-generation format. Unsupported retained receipt
types, semantic copy closure across sessions and all other original
projections and controlled backup copies remain subject to the full
deletion lifecycle.

### Explicit original session projection review

The source-bound deletion review now refuses unknown session files and
directories, interrupted-write scratch, nonempty lock files, symlinks,
hardlinks and nonempty independent code checkpoint directories. This
closed bounded shape check also applies to the earlier receipt-only
entrypoints; those still do not prove the contents of ordinary projections.

The stricter `compile_reviewed_projected_deletion` entrypoint additionally
requires one transient exact SHA-256-bound disposition for every present
supported per-session copy other than the independently reviewed canonical
journal. Ordinary current state, checkpoint, notes, reader state and history
index projections must exactly match their explicitly reviewed original
journal prefix, including the writer's deterministic byte serialization.
An older exact projection is not promoted to canonical authority. The
verification replays only the verified original in memory, never opens
a writable HistoryStore on the source, and preserves original event
objects. Empty locks and exact recognized terminal receipt copies have
distinct dispositions. Known receipt copies may reflect the original
pending enqueue record that was moved after acknowledgement, but their
payload and metadata must agree with the reviewed SQL receipt.

The complete inventory, file identity, ownership, permissions and bounded
read checks refuse missing, extra, stale, conflicting and unsupported
copies. Digests of omitted nontrivial source copies are transient review
input and must not survive as commitments in retained records. Empty
fixed JSON and empty lock metadata contain no private payload. Unrelated
notes and reader state remain in their exact surviving canonical events;
the staged root contains no executable projections, and execution across
gaps remains prohibited. Independent code-checkpoint and attachment event
references are deliberately refused by this stricter entrypoint even when
their original files are absent or the referring event would be retired.
External reader sources, other sessions, archives, attachment storage,
backups and semantic derivation closure require separate reviewed
coverage. This is not a live snapshot, activation or physical erasure
procedure; no original is modified or deleted.

### Read-only staged readers and explicit semantic-index source review

The staged history reader now uses the bounded, exact canonical journal
directly, including reverse reads, filtered pages, and lexical search.
It does not initialize or repair SQLite history or archive files while
opening or reading a staged root. Once an instance observes quarantine,
removing the marker cannot reopen that instance for writes. Direct archive,
operation-ledger and embedding-index entrypoints also refuse observed
quarantine; embedding lookup checks before calling its provider. Deferred
SQLite context managers repeat the check at actual entry, before the file
open and write pragmas. These checks do not claim a race-free transition
against an external concurrent filesystem writer, recall a provider call
already dispatched, or constitute independent restore authorization.

Ordinary mutable worker, orchestration, delegated-tool, preemption,
inference, prompt-instruction, and communication stores must refuse a
marked candidate root before construction or database opening. A deferred
connection rechecks at actual entry, and an instance that has observed
quarantine remains fenced if the marker is subsequently removed.
Scheduled wakeup and attachment stores also refuse ordinary access; the
inference coordinator checks before a capacity/provider probe, and
the runtime checks before constructing its model client or execution
stores, including when a quarantined HistoryStore is supplied explicitly.
Direct session execution and worker lifecycle locks refuse a marked
root before acquisition and recheck after acquisition. Malformed or
dangling marker entries are refusal signals, never restore permission.
These boundaries keep ordinary application APIs from modifying a known
staged generation. They are not an atomic barrier against arbitrary
concurrent filesystem mutation, a recall of already-dispatched requests,
or protection against a new process opening a root whose marker was
removed before it observed quarantine. All consumers still require
quiescence and independent deletion/restore authority. External data,
agent-data roots, live worker-history copy retirement and backup closure
remain separate; no ordinary runtime is admitted for a staged candidate.

The explicit projected-deletion review requires an exact original semantic
index file digest, complete per-row dispositions, and an exact cursor
disposition whenever the original index exists. Every row must refer to an
original agent-status field with the matching text digest and a bounded
finite numeric vector. Orphan, foreign, malformed, missing, stale or
unsupported index rows fail closed. No vector or old cursor is carried
into the replacement. Known original index commitments and exact retired
vector copies are refused in surviving supported records. The review does
not verify the old model's actual embedding fidelity or infer semantic
similarity; it relies on separately reviewed dispositions and source
quiescence. It does not activate or delete any live storage.

### Offline original archive-copy review

The explicit projected-deletion reviewer can account for one closed, private
in-root archive shard that is an exact prefix of the reviewed active canonical
journal. An independent transient review binds the full original catalog and
shard bytes, month and prefix length. The catalog must contain exactly the
same session, historical name, in-root path, event count and valid UTC archive
month. Every original event row and lexical row must match the prefix and
exact v1 archive schema; SQLite extent, integrity and lexical-index consistency
are checked without writing to the source. Unknown entries, sidecars, links,
foreign sessions, stale reviews, relocated catalog references and inconsistent
copies are refused. Original archive file commitments are transient known-copy
checks, not part of the staged deletion fence. The original archive is retained
unchanged; the candidate has no old shard and cannot execute. This is not
retirement of actual archive files, backup admission, restore activation,
physical erasure, or support for an archived-only or multiple-session history.

### Archived lexical search candidate integrity

Archive FTS rows are derived, not authoritative history. Before returning
any selected hit, the reader requires an exact integer sequence within the
catalogued range, no duplicate selected sequence, and a matching event in
the same shard. It verifies the event's own hash and compares the lexical
type and full stored content against its canonical event serialization.
A missing, forged or inconsistent candidate fails closed rather than
selecting unrelated history or exposing index-only text. The ordinary
history search also verifies the canonical chain when retrieving the
selected events. The direct archive search check is bounded by the hits,
not a whole-index completeness or independent whole-chain guarantee; it
does not certify concurrent arbitrary filesystem modification or restore
authority. No source event or index is repaired by a search.

### Offline original worker and inference derivative review

The internal execution-deletion reviewer covers the exact six tables in
the worker and inference stores, together with all active canonical
journals in the reviewed root. It requires an independently reviewed
event-count/tail commitment for each journal and a complete exact digest
and explicit disposition for every database row. The original source
remains unchanged. The bounded format requires closed, supported SQLite
files, non-archived terminal workers and terminal inference requests.
Unknown schema, unreviewed sessions, active runs, inconsistent worker
lifecycle, routing or inference outcomes, orphan links, or skipped
stream-worthy events within a worker cursor fail closed.

The selected synthetic deletion generation uses the existing canonical
compiler. Unrelated rows and shared inference-fairness records are
retained exactly. A worker link and its corresponding stream event must
be retired when their canonical source becomes a gap, rebound to the
exact replacement identity/hash when a surviving source's hash changes,
or retained unchanged when the source does not change. Explicitly
reviewed selected-session worker and request payload retirement keeps
opaque identities, original terminal outcomes and mechanical timestamps
rather than the old text/digests. Each original inference attempt has
a recorded observation that distinguishes missing dispatch evidence,
a recorded response, explicit no-send failure and unresolved or
conservatively fenced failure. None is permission to replay a request.
Retained content receives conservative known-copy and structured
source-reference checks across the reviewed sessions; semantic closure
is not inferred.

The supplemental artifact consists of one staged canonical journal,
its existing quarantine marker and an exact execution-projection JSON
file. It is not a replacement executable worker/inference database or
a complete composite history bundle. Its independent fence commits to
the new canonical generation and exact new projection bytes. Staging
never overwrites a root; admission refuses extra files, links, rollback
and unsupported projection shapes. Ordinary mutable stores and runtime
remain refused. The artifact does not carry the unrelated journals
themselves, archive shards, communication and orchestration-plan stores,
preemption records, attachments, other agent data, external copies or
backups. Their separate reviewed coverage, coordinated live retirement,
cross-store atomicity, executable restore and physical erasure remain
unimplemented. Current conservative bounds are 64 active journals,
20,000 total journal events, 20,000 total execution rows and 64 MiB
each for source journal bytes, encoded original rows and the new
projection. The existing per-store snapshot size limit also applies.

### Worker stream cursor integrity

Ordinary worker history projection requires a contiguous, same-session
slice supplied by the verified canonical history reader. A batch that
skips the durable cursor, repeats, reorders or mixes events is refused
without advancing the cursor. Overlapping slices from concurrent reads
are permitted only when their existing stream links and linked worker
event identities, types, timestamps and payloads exactly match the
verified source. A link beyond the cursor or a damaged overlapping link
is not silently adopted or repaired. All link additions and the cursor
advance remain in one database transaction. This is a structural and
existing-reference guard, not independent proof of a caller-supplied
event's original content or repair of unseen pre-existing corruption.


### Inspection-only CLI and remaining direct payload boundaries

Staged deletion candidates may be listed and queried by the ordinary CLI
only through the verified history inspection reader (session listing,
history show/detail). This route does not initialize the agent runtime,
operations log, telemetry exporter, provider, or coordination stores.
The marker probe and explicit inspection-only open fail closed on an
inaccessible or disappearing marker; the latter cannot create a fresh
ordinary history root. Other CLI commands refuse candidate storage. The archive, embedding, and
orchestrator-operation stores use the same sticky, fail-closed marker
observation: an inaccessible marker is not evidence of its absence. An
existing store and a deferred connection are refused before further I/O,
and later disappearance of an observed marker cannot reopen that instance.
Direct text artifact and attachment metadata APIs use the existing
sticky quarantine guard, including payload reads, writes and archival.
Code checkpoint creation and restoration verify canonical execution
and active source authority before touching workspace files. This is a
cooperating preflight, not a transaction spanning an arbitrary external
filesystem change, a complete inventory of all derivatives, or live
deletion/restore authorization. CLI fixtures explicitly isolate storage
and operation logs from owner roots.

Direct registry inspection of a quarantined history is restricted to the
exact built-in history search, window and analysis tools, subject to normal
configuration and permission checks. These contexts construct no ordinary
agent environment, expose no delegated capability or semantic provider,
and require candidate inspection even if the marker disappears before the
prepared invocation runs. Other prepared tools are refused if quarantine
is observed before execution. This does not constitute a cross-process
transaction or permission to restore or activate a deletion candidate.

Archived lexical retrieval applies a requested historical sequence cutoff
before the bounded ranking candidate selection. Future hits must not consume
an earlier history query's result budget. Newly written private archive shards
check FTS posting integrity before publication. Before retiring a canonical
active journal, the archive readback checks exact event/FTS row coverage and
the linked event chain, refusing an omitted, duplicated or mismatched lexical
row. The explicit coverage check on the closed shard also requires the exact
v1 FTS5 declaration and the supported SQLite native read-only
`PRAGMA integrity_check` result. This detects internal posting/content
mismatches even if every logical FTS row still matches the canonical events.
The idempotent already-archived readback applies the same check; neither
path repairs a damaged shard. Ordinary bounded searches still do not scan
the whole index, and this check is not independent proof of source truth,
a fence against arbitrary concurrent writers, selective deletion, restore
authorization, or physical erasure certification.

### Fresh-byte sealed offline deletion bundle

The separate internal sealed staging/admission API builds a new composite
deletion candidate through the existing reviewed logical staging workflow,
then binds all five exact closed files (manifest, journal, three databases)
to an independently retained external SHA-256/size inventory. It refuses to
re-seal a pre-existing root. Admission requires that trusted seal as well
as all existing logical and quarantine checks; identical logical SQLite
rows/schema do not justify accepting changed file bytes, including residual
payload in unused pages. An exact relocated private copy can be verified
without rewriting it. This is a bounded fresh-generation byte-integrity
contract, not proof of physical erasure, semantic copy closure, current
owner authorization or freshness of an independently supplied seal. The
original and older backups are NOT deleted or activated by this API.
Unsealed logical verification remains a distinct limited diagnostic.

### Booked core metadata timing

Successful context compilation and the independent post-queue dispatch
preflight retain separate local timing summaries for their existing metadata
helper calls. Fixed method/path aggregates contain attempt and transport
completion counts, lock wait and helper elapsed nanoseconds. The phase
partition is reported only for calls with exactly one observed connection
factory and a returned response: before factory, factory to helper-returned
response, and response through helper exit. This is local elapsed time,
including broker control and transport overhead, not a credential-only or
provider queue measurement. Missing observations have an explicit coverage
denominator. Summaries contain no request bodies, response text, credentials,
or arbitrary exception strings. Scopes are thread-local; nested scopes are
inclusive, and generation streams are excluded. Transport completion is not
semantic validity of the decoded response. Existing per-request authorization,
native tokenizer identity bookends, exact budgets, and fresh dispatch
verification remain unchanged. No timing observation authorizes replay.

Model-request context provenance links matching durable evidence, not merely
another compilation with the same numerical token budget. The prompt record
must match exact serialized text, contract name, components, native role
ranges, prompt artifacts and budget. A compilation record must also match the
full budget, serialized prompt hash/length, and ordered component accounting
including the constraint-schema text hash. Incomplete historical accounting
remains unlinked. Multiple identical records can still exist; the latest
matching evidence reference is not proof of a uniquely causal compiler
invocation. This diagnostic identity check does not alter model admission,
tokenization, permissions or replay authority.

Offline execution-derivative review preserves local model-attempt chronology.
A recorded response is compatible only with the final completed inference
attempt; both historical response-before-finish and current native
finish-before-response ordering are supported. Progress and failures or
preemption after a dispatched attempt must belong to its still-open
start/send/requeue/finish interval. A completed inference without a durable
response remains unresolved. Queue-only preemption is not a recorded provider
dispatch. Dispatched preemption is retained as a distinct local observation
(preempted_original), not proof of physical provider interruption, successful
output or replay authority. All projected attempts remain replay-forbidden,
and the projection remains a quarantined, non-executable supplemental artifact.
Unsupported histories with ambiguous attempt numbering or missing exact
identity are not silently repaired or authorized for restoration.

### Optional closed model-preemption review

The execution projection has a version-two opt-in for the three exact
model-preemption tables in addition to the existing six worker/inference
tables. Every original row still requires an independent exact disposition.
Active model calls, nonterminal requests, unsupported schema, unreviewed
sessions and inconsistent canonical interruption identities fail closed.
For ordinary canceled turns, a completed run-cancellation row must match
its exact canonical started/canceled run. Selected coordinator rows must
be explicitly retired, preserving identities, terminal observations and
timestamps without original message, reply, routing label or cancellation
reason. Unrelated rows remain exact. Known retired message/reply/reason
copies are checked against the reviewed canonical and derivative content.
A historical replay record is an observation, not new replay authority.
Completed local cancellation is not proof of provider physical stop.
Other cancellation paths without the supported canonical turn evidence
remain refused. Version one still verifies only its original six tables.
Neither version is a complete deletion bundle or executable restore;
other stores, external effects, backups and semantic copy closure remain
separate. No original or live coordinator is modified.

### Integrated closed single-session deletion review

The integrated reviewer requires one exact closed original with the
supported conversation, receipt, per-session, embedding/archive, and
all three execution stores. It combines the recognized retired
execution and receipt/embedding lineage before checking surviving
canonical events and retained rows in both sets of stores. Exact
copies of selected cancellation text in retained control receipts,
retired operation messages in retained worker payloads, and known
retired embedding arrays in execution payloads are refused.
All source dispositions are explicit. Legacy standalone APIs keep
their narrower scope. Unknown stores, additional sessions and
unsupported projections fail closed.

The paired staging API builds two quarantined child artifacts (sealed
history and version-two execution projection) under an additional
canonical quarantine marker. Both must match the same trusted
canonical generation; the exact paired fence is retained outside
the bundle. Verification is read-only and refuses missing, mixed,
changed or additional files, unsupported execution scope and
re-capture of an existing destination. No writable restoration,
full semantic copy closure, arbitrary concurrent-writer fence,
backup erasure, fresh deletion authority or physical erasure is
established. Only the history child supports existing read-only
history inspection; neither child nor outer bundle can execute.

Known retired embedding-vector copies are also checked in complete strict
JSON containers or strings embedded in retained text fields (including
JSON object keys), with exact finite numeric identity rather than textual
number formatting. This closes the whole-JSON serialization path in
canonical events, retained receipts and integrated execution payloads.
Nested decoding is bounded to eight layers and sixteen million characters
per retained value; duplicate-key/nonfinite or over-bound structured
decoding fails closed. Unparseable ordinary text is not interpreted as
structured JSON. Literal checks remain separate. Arbitrary substrings of
prose, unknown encodings, approximate numeric vectors and semantic copies
are not certified absent. No live deletion or restoration authority follows.

### Local tool deadline and durable no-replay boundary

The local threaded tool registry validates finite positive deadlines before
submitting the callable. A completed callable's own TimeoutError is not
a controller deadline. If the controller stops waiting, it records whether
the queued invocation was canceled before it started. Otherwise the thread
may continue and its completion is unverified. For stateful and side-effect
tools that uncertain outcome ends the current action/turn before another
tool or model request. The canonical tool-error flag (not a derived search
index or a later thread exit) fences automatic same-session runtime and
worker continuation, including pending controls, revived queues and the
orchestrator fast-reply entrypoint. No automatic clearing or retry is
implemented. Existing pure-tool error recovery and caller-managed timeouts
remain separate. This does not forcibly kill a running tool, establish
whether an actual external effect occurred, repair legacy generic timeout
records, cover a process death before the deadline receipt is durable, or
certify every provider-specific failure. Independent effect reconciliation
is required; the ordinary resume path cannot supply that authority.

For new journal-managed local threaded stateful/side-effect tool invocations,
the runtime commits an exact call-ID/name/kind dispatch intent before the
executor submits the callable, after configuration validation and permission
preparation. Recovery uses the verified canonical journal (not the SQL index)
to require one matching earlier tool_called and exactly one later matching
tool_result or tool_error. Missing, duplicate, reordered or mismatched
receipts keep execution fenced, including ordinary worker, pending-control
and same-session tool entrypoints. A committed intent followed by a crash
before actual submission remains conservatively blocked. A matching ordinary
error is evidence of a returned error, not proof of no external effect;
the separate explicit uncertain deadline flag remains non-replayable. Legacy
tool_called events alone are not retrospectively treated as execution.
This covers this journal-managed local threaded path, not provider/delegated
tools, caller-managed execution, arbitrary direct registry use, complete
storage loss, physical thread stop or automatic effect reconciliation.

An explicit negative side-effect verifier (including a verifier exception
or a non-boolean success value) is not an ordinary recoverable tool error.
The runtime retains the exact verification evidence and an uncertain-effect
flag on both the verifier event and error receipt. It stops before the next
tool/model dispatch, and the orchestrator does not advance active plans on
that terminal outcome. The canonical recovery check also refuses a prior
negative verifier associated with an exact threaded dispatch intent, even
if older code subsequently recorded an ordinary error or a success-shaped
receipt. A later receipt alone cannot establish independent reconciliation.
Legacy pre-intent generic errors are not reclassified. A positive boolean
verification preserves normal execution. This does not certify external
effects, automatically reconcile uncertain operations, or classify all
tool-raised exceptions.

For journal-managed threaded tools declared as side_effect, an exception
after the committed dispatch intent (including invalid returned result
types or output-schema failures) is now explicitly uncertain. The runtime
retains the original exception type and evidence, stops subsequent
dispatch, and fences same-session recovery. A controller-generated
deadline is identified by the actual wait/cancel path, not merely by the
exception class a callable may raise. A controller-confirmed cancellation
before start and failures before the dispatch intent remain recoverable.
This conservative rule can also stop after a side-effect callable fails
before making a change, if no independent no-effect receipt exists. It
does not reclassify earlier generic errors, all stateful/read-tool
exceptions, caller-managed execution, delegated/provider results, or
successful background-process receipts. No automatic effect reconciliation
or external outcome proof follows.

### Runtime-managed external adapter recovery

A runtime-managed external adapter now requires an exact current catalog
binding and provider identity, and records an external dispatch intent
before calling the adapter. Any returned execution error, malformed
adapter response or exception after that boundary is conservatively
unverified, not evidence of no external effect. The original expected
tool/provider identity stays on the receipt; a mismatched response is
not relabeled as successful. The current action stops before more tools
or model requests. Canonical recovery requires the exact original
tool, provider, executor, call ID and ordered result; an external error
or incomplete intent remains fenced even if a derived index omits it.
A correct positive adapter receipt permits normal continuation but is
not independent proof of a physical provider effect. No provider
transport, authorization, retries or client-delegated execution protocol
is changed. The rule does not retrospectively reclassify legacy calls
or provide automatic external reconciliation.

External MCP HTTP requests do not follow redirects. An HTTP 401 or 403
after tools/call does not establish that the call had no effect and never
triggers automatic credential refresh and resend of that call. Only read-only
tools/list retains one forced credential refresh after 401; 403 remains a
refusal. The current configured endpoint remains authoritative. Non-2xx
responses retain failure evidence. JSON-RPC responses must have exactly
one result or error member. Explicit non-complete tool results and malformed
content, structured content or boolean isError fields are refused rather
than normalized into successful receipts. Legacy complete results without a
resultType remain supported. No automatic multi-round-trip input handling
or real provider/TLS/authorization acceptance is implied by isolated tests.

Ordinary text-artifact archival verifies the exact direct metadata/text
pair inventory and streams every original and retained payload for byte
identity before active history retirement. An existing archive is not
accepted merely because its filenames match: only the two path fields
may change, and measured content and all other metadata must agree.
Unexpected files, missing pairs, indirect/linked files, corrupted data
and unreconciled staging directories are refused. Fresh copies are
written exclusively, synchronized and read back; interrupted staging
is preserved rather than deleted on retry. An already archived history
checks the available archived artifact pairs on idempotent readback.
This guards the cooperating quiescent archival workflow; absence of an
artifact directory is not proof of complete historical backup coverage.
It does not authorize restoring an executable or deletion candidate root,
classify arbitrary external writers, or certify every attachment or
historical backup.

Active session retirement refuses known code checkpoint history, nonempty
or indirect checkpoint storage (including interrupted snapshots), and
unrecognized direct session children or unsupported control-projection
entries. The journal and workspace checkpoint bytes are independent: an
archive of one is not an archive of the other. The inventory is checked
before writing the replacement archive and again before removal. A session
with a checkpoint remains available for ordinary authorized workspace
recovery; read-only history copying remains possible. Checkpoint creation
and restoration hold the same session execution fence as turns until their
canonical receipt is written, preventing a cooperating archive from
removing a snapshot in progress. This is a conservative refusal, not
checkpoint relocation or proof of complete backup, arbitrary filesystem
writer exclusion, or executable history restore.

Missing or unverified archived control-acceptance evidence is surfaced as
history corruption during cancellation and retirement, not a successful
absence check or an unhandled archive-storage exception. The original
pending receipt remains authoritative until the source can be verified.

### Reviewed current-generation backup-set recovery

An independent trusted integrated deletion fence and explicit bounded
inventory of up to sixteen named direct child copies can now be checked as
one closed, private backup directory. A missing, extra, linked, mixed, stale
or changing copy refuses the entire reviewed set; a valid single copy does
not justify ignoring the other declared copies. The verifier does not infer
inventory completeness outside that directory or capture authority from an
older backup. All declared copies must match the same current exact
integrated fence, with the original logical and byte-integrity checks.

The new offline restore helper accepts one explicit reviewed copy and an
absent direct destination outside the set. It verifies all copies before
writing, streams only the exact supported files, synchronizes the trusted
quarantine markers before making child payloads visible, and rechecks the
restored artifact and the source inventory. It neither overwrites an
existing destination nor falls back to another copy. Interrupted staging
is retained and refused as incomplete. The recovered artifact remains
quarantined and is suitable only for the already supported inspection
boundaries, not live activation or execution. This is a bounded cooperating
closed-snapshot recovery contract, not global backup discovery, deletion
authorization, physical erasure, arbitrary concurrent-writer isolation,
or proof of selective-deletion copy closure across the host fleet.

Quarantine now also refuses ordinary mutable-store access when a marker is
observed on the supplied or resolved ancestor path. A child folder created
during an interrupted integrated backup restore cannot acquire ordinary
storage merely because its own marker has not yet been written. This covers
existing and not-yet-created descendants, direct aliases and inaccessible
ancestor markers, with the existing sticky per-store refusal. Inheritance is
only a refusal signal: read-only candidate inspection still requires the
child's own valid marker and verified content. An ordinary sibling outside
quarantine remains usable. This is a cooperating path check, not atomic
filesystem isolation against arbitrary concurrent path changes.

### Bounded streaming canonical deletion review

A separate offline streaming path accepts an independently digest-bound,
private closed canonical source journal up to 256 MiB, with up to 20,000
records, 8 MiB per exact encoded record, and at most 256 explicitly selected
messages / 8 MiB aggregate selected text. It preserves the existing exact
disposition, visible-message selection, stale source identity and known
selected-text checks. The first source pass retains only bounded identities,
dispositions and selected text. A second verified source pass streams
sanitized canonical records, with a separate bounded output readback before
the final manifest is published. Both passes check source identity, complete
raw digest, canonical encoding, exact sequence and hash chain. It does not
read all source or result payloads into a list, silently truncate an event,
or relax an independent review when a source is too large.

A new exclusive staging root receives an incomplete quarantine marker before
any journal payload is written. Interrupted or rejected staging is retained;
no valid manifest is published before the candidate journal is verified.
Admission uses an independently retained canonical generation, exact byte
extent and SHA-256, with a closed two-entry root and one journal, direct
single-link files, no extra derivatives or staging files, and rechecked
file identities. Existing smaller readers and integrated composite/backup
formats retain their original bounds; this helper does not make a larger
candidate inspectable or executable through those paths. No current-source
quiescence, cross-store or semantic copy closure, later deletion generation,
live activation, physical erasure or arbitrary concurrent-writer isolation
is established by this canonical-only qualification.

The streaming inspection helper can return at most 256 records and 8 MiB
of exact encoded window content per request, starting at an explicit
sequence. It scans and verifies the entire trusted journal before returning
that window, so an intact prefix cannot hide a corrupt suffix. Requests
exceeding the return budget fail rather than truncating a record or
silently returning an incomplete window. This is a linear-time bounded
read path for closed candidates, not an indexed search, legacy CLI
integration or authority to resume a deleted-history session.

The explicit offline CLI `swaag history-stream verify --candidate ROOT
--fence FILE` checks the entire streaming artifact. `swaag history-stream
window --candidate ROOT --fence FILE --start-sequence N --limit N
--max-bytes N` returns a verified bounded JSON window only after complete
admission. Both require a separate explicitly supplied direct, private,
single-link fence file and reject duplicate keys, oversized files and
candidate-local authority. The operator must independently establish the
fence's provenance; a separate location alone is not trust. Neither command
loads agent configuration, initializes ordinary history/runtime/logging,
sends model requests, changes the candidate, or enables restore execution.
A refusal emits no journal output. A supplied `--config` is refused.

Combined tool-action batches recheck worker-run cancellation before entering
the batch, before each remaining call and after the durable completed
receipt of a local or successful runtime-external call. A completed
effect or observation is not erased because cancellation arrived during
execution. An uncertain external or local effect retains its independent
no-replay stop and reconciliation requirement. This is a cooperative
dispatch boundary, not a guarantee of terminating an already-running
tool, atomic exclusion against a cancellation arriving between check
and dispatch, or remote provider cancellation.

A selected local or runtime-external tool is rechecked for cancellation at
its final controller dispatch boundary, after preparation but before an
inline invocation, threaded submission or external dispatch intent. A
selected-but-unstarted call receives a durable `ToolDispatchCancelled`
error with explicit no-dispatch evidence and matching call identity. No
successful result or effect is claimed. New delegated client requests
also recheck cancellation before recording new work. Existing dispatched
or pending effects remain governed by their original receipt and recovery
rules. These are cooperative pre-dispatch checks, not atomic exclusion
against a cancellation arriving after the final check, termination of an
already-running operation, or proof of remote provider quiescence.
