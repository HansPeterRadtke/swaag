# Separate native Qwen **two function calls in one model response** acceptance

This is a distinct, default-off, source-backed first-party SWAAG tool mode.
It exists because a real resident Qwen trial correctly generated **two**
`python_source_structure` calls in the same original assistant response,
matching both user-requested source paths in the requested order with
**different original provider-generated tool-call IDs**. The earlier strict
sequential native controller rejected that response because its one-call
boundary did not allow the model's correct batch. It executed **zero** tools,
recorded a durable `model_call_failed`, suppressed automatic retry, and
preserved the raw original native fragments in private source history. Its
original provider request was **not** replayed. The exact private diagnosis
is in the enrolled owner's Thor receipt
`receipt-CALTASK_317717af9d40794f5363/original-real-provider-batched-native-tool-diagnostic.json`.

The new `src/swaag/native_batch_source_agent.py` uses an **explicitly separate
opt-in** from the original native one-at-a-time path or the normal SWAAG
JSON-action agent. Only one registered `python_source_structure` function
schema is offered, but the model may call that exact function **twice** in one
native `assistant.tool_calls` response with two distinct provider IDs, each
matching one of two different original user-authorized absolute source paths.
The tool executes **read-only**, through the existing registered permissioned
filesystem source reader and AST parser. No shell, source execution, write,
browser, delegation or broad tool catalog is granted. Model-provided IDs and
original raw argument bytes are never invented or normalized into new calls.

The actual provider-sent function-call event and original stream fragments
are durably recorded before tool dispatch. A **single cross-process session
lock** independently verifies the original session hash chain, accepted native
response, exactly two ordered function calls, original user's file authority,
the current registered tool class/schema/read roots/permission and the
absence of any earlier model/tool failure or attempt. Both calls are validated
before starting the first one. The first permitted source read is recorded as
`tool_called`, real source-read events, then `tool_result`, followed by the
second distinct real read. Any failure records the attempted effect and never
retries that original ID, even after a crash or ambiguous provider result.
Only after both original results are complete does the serializer build the
exact native `assistant.tool_calls`, `tool`, `tool` role sequence from the
original provider IDs and source-linked results. The previous one-call path
remains strictly unchanged by default.

The final model request is independently admitted again. Every provider POST
requires the current Raspi resource-broker lease and matching enrolled
project model/lease claim, checked live resident Qwen model identity and idle
single inference slot, and exact model-free `/props`, `/apply-template` and
`/tokenize` context budget verification. The final request has exactly
`system`, `user`, `assistant`, `tool`, `tool` roles. No new functions are
advertised in the final request. Its answer must be **strict JSON**, with
`first:{count,first_test}`, `second:{count,first_test}` and `combined_count`
keys and source-specific values. Duplicate keys, extra fields, nonfinite
numbers, wrong mapping, missing facts or incorrect types fail a separately
durable `completion_evaluated` event and **do not** create a successful
`turn_finished` receipt. An already-sent final request is never retried.

A *separate* fresh owner authorization and new broker lease may resume only
the **still-unsent** final model request after the two original source reads
have both genuinely finished. The read-only source verifier reconstructs the
original immutable provider function and tool receipts. A previously sent,
uncertain or completed final model request can never be replayed. Resumption
cannot be used to disguise a denied tool action or an unverified prior model
output as success.

## New fixed source-pinned original C; not a replay of earlier tasks

The owner-only one-use experiment is
`scripts/demos/nov29_native_batch_two_source_C_once.py`, with the separate
read-only original-source verifier
`scripts/demos/verify_nov29_native_batch_two_source_C_once.py`.
This original names **two new source files** distinct from the earlier A and
B two-source scenarios: `tests/test_native_batch_source_agent.py` followed by
`tests/test_native_tool_protocol.py`. Its task explicitly requests two native
function calls **in one provider response**, then source-grounded strict
JSON. The original Git revision, each source blob hash, original user text,
registered tool schema, original AST top-level test counts/first test names,
model profile, authority and unique one-use source receipt are frozen
**before** any provider POST. The model is not given the counts/names as part
of the original user request. A new run from this original must never be
replayed after uncertain effects; old experiments keep their own protected
immutable session and provider logs.

From a separately owned **clean detached** Git checkout and an isolated
qualified Python and SQLite runtime, prepare a **fresh** protected original:

```sh
SWAAG_BROKERED_NATIVE_MODEL_URL="$PRIVATE_REGISTERED_QWEN_ENDPOINT" \
python -m scripts.demos.nov29_native_batch_two_source_C_once \
  --repo "$FROZEN_C_SOURCE" --evidence "$PRIVATE_C_ORIGINAL" --prepare
```

Only after separately observing an idle shared inference slot, an active
Raspi owner resource broker reservation and a matching registered project
model/lease dependency, the new original may be started **exactly once**:

```sh
SWAAG_BROKERED_NATIVE_MODEL_URL="$PRIVATE_REGISTERED_QWEN_ENDPOINT" \
SWAAG_NATIVE_BROKER_NEW_C_TWO_SOURCE_BATCH_ONEUSE=1 \
python -m scripts.demos.nov29_native_batch_two_source_C_once \
  --repo "$FROZEN_C_SOURCE" --evidence "$PRIVATE_C_ORIGINAL" \
  --run --lease-id "$ACTIVE_OWNER_QWEN_LEASE"
```

After the observed own process exits, release only its own lease, remove only
its finished current model dependency, and independently inspect the original
stored provider/source events without sending another request or executing
another tool:

```sh
SWAAG_BROKERED_NATIVE_MODEL_URL="$PRIVATE_REGISTERED_QWEN_ENDPOINT" \
python -m scripts.demos.verify_nov29_native_batch_two_source_C_once \
  --repo "$FROZEN_C_SOURCE" --evidence "$PRIVATE_C_ORIGINAL" \
  --out "$PRIVATE_C_ORIGINAL/independent-verdict.json"
```

The independent verifier opens the exact original Git blobs and recomputes
both AST oracles, then checks the first original real model response's **two
actual provider-native function IDs**, ordered tool arguments, logged
read-only source file events and results, two distinct real tool invocations,
source hashes, the actual final model request's five roles, exact per-request
model-free context tokens, completed provider stream, strict final JSON and
durable completion evaluation/turn. It verifies no extra model/tool calls,
unauthorized effects, failures or automatic retries. A successful process
exit, plausible model text or passing test-file existence is **not**
independent original model acceptance.

## Local HTTP tests and limitations

Tests exercise the genuine first-party native streaming parser against a
fresh local fake-provider HTTP/SSE server, two separately issued original
provider tool IDs in one response, two actual registered filesystem AST reads,
second native model request and strict final source mapping. The negative
cases include a wrong second file, duplicate provider ID, truncated first or
final stream, incorrect first/second mapping, unsafe source permissions and
attempted original replay. A separate source-only recovery test cancels after
two real local registered reads, then completes the still-unsent final answer
from a fresh original session reader without repeating either source tool.

These source-only tests do not establish the real Qwen model's final batch
quality, real latency or general agent task success. The earlier real model
**did** produce two correctly ordered provider calls but **neither** was
executed by the old controller. That historical failed request is kept
separate and has not been retried. A fresh, separately broker-admitted model
original C with an independently accepted verdict is necessary before making
a claim of real batch source inspection capability. No voice/Android code,
external account, website, live trade or owner background service is changed.

## Actual first C model admission and revised failure evidence, November 29

The new original C was independently prepared in a clean, detached Thor Git
checkout at source revision `fb262cb3b6b6a0a3dd505013dbe1b25724bff7ee`
with a separate protected owner receipt. Its original Git source-derived AST
oracle contains **five** top-level test functions for the first source and
**ten** for the second, combined **fifteen**. Those counts and names were
not embedded in the original user request as answers. The installed isolated
Thor runtime met the project Python and SQLite minimums. The actual resident
Qwen model's **model-free** native chat renderer and tokenizer accepted both
`system/user` function-call and `system/user/assistant/tool/tool` final
message forms at **658** and **1,269** input tokens respectively, with no
inference POST and no tool effect.

A new owner model resource-broker lease and matching Raspi project-exchange
model dependency were registered before a proposed model request. The final
direct `/slots` check then observed the shared **single** inference slot
occupied by another user. The task was **refused before any original model
POST**, with no one-use-started marker, no session journal, no registered tool
execution, and no later final message. Its unused resource-broker lease was
released; its project model dependency was removed, and the original was
**not retried**. The precise private no-send evidence is retained under this
receipt at `C-original-busy-slot-no-model-post-verified.json`. This is an
external shared-model resource admission limitation, not a model reasoning
failure or a verified real two-tool run. The prior B failed original remains
preserved and separate.

The source-only adapter now also preserves bounded diagnostic metadata for a
rejected native provider response: completed native call count, names, stream
finish/DONE status, and available original prompt/output token and provider
timing observations. It does not expose original provider IDs, raw arguments
or private paths in ordinary owner-facing reports, elevate any tool authority,
or permit a retry. This differentiates a correct provider batch rejected by an
old one-call controller from a genuinely wrong, incomplete or unauthorized
function selection without repeating the original provider effect.

## Independent original source-read fidelity and diagnostic CLI

The independent original Git verifier now validates each **actual permissioned
file-read event**, not merely a tool's reported source hash and AST counts.
It matches both ordered `file_read_requested` events to the two requested
absolute paths and explicit `python_source_structure` reason, then matches
the following `filesystem_read` original path, source-relative path, exact
text SHA-256 and character count to the **original frozen Git bytes**. Each
read event must occur after its corresponding `tool_called` and before the
corresponding `tool_result`. A source test deliberately altered a fake
provider's `filesystem_read.text`, then recomputed a hash-valid event chain
and updated all dependent source references while keeping plausible tool
results. The independent oracle **still rejected** it. No real owner model
journal was modified to perform this negative check.

For a narrow crash window where exactly **two real read-only source results
are already committed** from one accepted provider batch, but the final model
POST was never sent, SWAAG now offers an additional read-only diagnostic:

```sh
python -m swaag --config "$ORIGINAL_PRIVATE_CONFIG" \
  history native-batch-resume-status "$ORIGINAL_BATCH_SESSION"
```

The CLI independently verifies the original hash-linked session, provider
fragments and two distinct call IDs, registered tool schemas and current
read-only source permission, exact two result hashes and the absence of a
previous final `model_request_sent`. If all the source checks pass, it reports
`source_eligible_requires_fresh_admission`, which **does not authorize any
model request**. An already-sent final request, incomplete original provider
stream, tool failure, invalid input, revoked permission, malformed or tampered
history instead returns `not_eligible`. It never sends HTTP, executes tools,
rewrites history or outputs private source paths or raw provider call IDs.
The actual final-only recovery entrypoint still separately requires an explicit
new user authorization, currently active Raspi broker and matching project
model registration, confirmed idle Qwen slot and cancellation authority.

Local first-party HTTP regression tests run the CLI from a **separate fresh
operating-system process** after the first two completed tool results, verify
positive eligibility without contacting the fake model, complete the final
under fresh explicit simulated model authority, then re-open the CLI and
verify it rejects the already-sent final. They also test tampered and unknown
provider source. These are local bounded tests, not evidence of a successful
resident-Qwen batch run or actual recovery from an uncertain POST.

## Stronger core recovery from recorded permissioned source reads

The core source verifier now independently reconstructs each of the two
original `file_read_requested` and `filesystem_read` pairs when the session
is resumed or a final response is about to be sent. It requires the precise
path, source read reason, corresponding registered provider call ID, event
order, bounded source length, exact UTF-eight text digest, and reported
character count to match each recorded tool result. It then **reparses the
recorded source text as Python AST** and compares every original top-level
function and class name, declaration line, asynchronous-function flag and
all reported counts against the registered tool output. It does not run the
source or acquire permission to write a file.

The source-only negative tests deliberately altered either the recorded
file-read contents or the reported AST declaration count/name in a *copy*
of a valid local journal. They reconstructed the whole event hash chain and
updated dependent event references, rather than simply causing a trivial
hash mismatch. The core controller still refused an unsent final model
request. In each case the original actual journal and fake provider request
count were unchanged. This strengthens native tool-result authenticity in
its bounded recorded read scope; a user with arbitrary access to rewrite
both the original source files and all trusted local records still requires
separate Git-based original verification for provenance.

## Prevalidate both physical source files before either batch tool executes

The bounded two-tool batch now performs the same scoped filesystem path
resolution and maximum source-file size check for **both** user-requested
files before recording the first `tool_called`. Merely validating the two
function arguments as strings and checking that the source-reader tool is
enabled is insufficient: an absent second source, a source larger than the
registered two-megabyte AST limit, or a symlink that leaves the allowed
workspace could otherwise be discovered only **after** the first source was
already read. The preflight also compares the two resolved physical files
using filesystem identity, refusing a symlink alias or hard link that makes
apparently different paths refer to the same underlying file. Neither tool is
executed when one of these conditions is already invalid. The preflight
itself does not read source contents, create made-up original read events,
relax read roots, or retry an original provider effect.

Five real first-party local HTTP/SSE regression cases cover missing,
oversized, symlink-escaping, same-file symlink and same-inode hardlink second
sources. All five demonstrably failed before this correction with the first
source tool already executed, and now fail closed with **zero** registered
source tool calls or final provider requests. This prevents predictable
partial work, but it is not an atomic filesystem snapshot: files can still
change between preflight and execution, and execution retains its own fresh
permission and size checks. When an original model request has already been
sent, it is not replayed to correct a denied file.

The core batch also preserves exact native-token context limits separately
for the first model request and the model's later source-grounded final
request. A local source test forces an impossible first rendered native
request; the preflight sends **zero** generation requests and executes no
registered tool. A second test allows two real registered source reads but
makes their final native-role context too large for the observed model
window; SWAAG refuses the **unsent** final model request, preserves both
original tool results and their hash-linked source, and reports that a new
separate broker/model admission would be necessary for any later final-only
continuation. It never automatically retries, silently truncates tool
results, or labels the partial turn successful. Both are local HTTP tests,
not a claim of successful resident Qwen inference.

## Separate owner-original E: model context and orchestrator control source coverage

A further independently authorized and **new** original uses
`scripts/demos/nov29_native_batch_two_source_E_once.py` with read-only
`verify_nov29_native_batch_two_source_E_once.py`. Its first source is
`tests/test_context_compiler.py`; its second is
`tests/test_orchestrator_controls.py`. This is a different original user
request, fixed path pair, immutable Git/blob source, strict original AST
oracle, one-use schema/session/marker and explicit opt-in from A, B, C and D.
It requests exactly two provider-native read-only AST functions in **one**
assistant tool-call response, then a separate strict JSON answer matching
both original source counts and their first test names. The user message
does not contain the answers. The existing original source verifier
rechecks both actual registered file-read events, strict source AST facts,
provider-issued function IDs, final tool roles, exact token budgets and
no-retry one-use history. Its source-only local HTTP tests also protect
against wrong second paths, modified source, and cross-scenario module
state leakage; passing tests do not establish a real resident Qwen run.

Prepare the new original only from a clean, detached source revision and a
fresh protected directory, without contacting the model:

```sh
SWAAG_BROKERED_NATIVE_MODEL_URL="$PRIVATE_OWNER_QWEN_ENDPOINT" \
python -m scripts.demos.nov29_native_batch_two_source_E_once \
 --repo "$FROZEN_E_SOURCE" --evidence "$PRIVATE_E_ORIGINAL" --prepare
```

Only with a fresh independent real owner broker reservation and registered
project model dependency, checked idle shared Qwen slot immediately before
each model POST, exact model-free template and token budget verification and
explicit new one-use authority:

```sh
SWAAG_BROKERED_NATIVE_MODEL_URL="$PRIVATE_OWNER_QWEN_ENDPOINT" \
SWAAG_NATIVE_BROKER_DISTINCT_E_ONEUSE=1 \
python -m scripts.demos.nov29_native_batch_two_source_E_once \
 --repo "$FROZEN_E_SOURCE" --evidence "$PRIVATE_E_ORIGINAL" \
 --run --lease-id "$NEW_ACTIVE_OWNER_BROKER_LEASE"
```

After the own process has exited and its exact resource reservation is
released, separately validate without sending HTTP or running tools:

```sh
SWAAG_BROKERED_NATIVE_MODEL_URL="$PRIVATE_OWNER_QWEN_ENDPOINT" \
python -m scripts.demos.verify_nov29_native_batch_two_source_E_once \
 --repo "$FROZEN_E_SOURCE" --evidence "$PRIVATE_E_ORIGINAL" \
 --out "$PRIVATE_E_ORIGINAL/independent-verdict.json"
```

Never retry any possible provider POST or previously refused original,
including A/B/C/D. Missing permission, denied resource admission, model
inference failure, incomplete tool execution and unverified final answer
remain distinct source states; none is a successful completed real task.

## Durable model-versus-tool preflight refusal classification

A valid original model response may contain exactly two permitted, ordered
native source functions, yet current source permissions can still refuse a
file before execution. The controller now records an explicit
`tool_preflight_denied` event after the accepted provider response and before
any `tool_called`. Its source links identify the original model request and
response hashes, while a bounded denial code distinguishes invalid tool
scope/schema, missing/escaping/oversized files, or two paths pointing to the
same physical file. It records zero attempted tools and an explicit
no-automatic-retry flag. It never embeds raw source paths, original model
arguments, or provider-issued call IDs in the refusal event.

This is **not** misclassified as a failed model request or an executed tool
error. The durable session's independent failure metrics distinguish the
preflight refusal, and a fresh runtime's read-only
`history native-batch-resume-status <session>` reports the bounded denial
code, the original non-replayability, and that a new independently authorized
source task would be required. It cannot authorize recovery of an already
sent original model response or execute either tool. Five local streamed
first-party function-call cases verify the event's hash links, zero actual
tool calls, recovered failure metrics, refusal reason and unchanged original
history after inspection. A separate model request remains necessary for any
future genuinely new source task, with its own broker/exchange admission.
