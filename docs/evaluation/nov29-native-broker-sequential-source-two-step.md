# Experimental Qwen-native sequential two-source task: one durable user turn

The new adapter `src/swaag/native_multi_source_agent.py` implements **two
sequential model-selected first-party native functions** followed by a native
model answer, in one original SWAAG session with one real user request. Both
registered tool calls are `python_source_structure` on two **different**
permitted Python sources. This is strictly read-only source inspection, not
unrestricted multi-tool delegation. It is separate from the already verified
one-tool original Qwen calculator and AST tasks, and from the verified
cancellation-and-new-process final-only recovery. None of those original
provider requests may be replayed or relabeled as this new task.

The normal SWAAG production agent remains the original JSON-action controller.
The experimental source adapter is only available through a separately
explicitly authorized entry point; it never starts itself or broadens the
public loopback test interface. The only allowed registered tool in this
experimental sequence is `python_source_structure`, with explicit source
read-roots, stateful read permission on, side-effect permission off and all
unoffered tools unavailable. It uses the existing actual registered SWAAG
permissioned file reader and AST parser, which emits immutable
`file_read_requested` and `filesystem_read` original events. It does not
execute source, load another model, open a browser or modify source files.

## Source and model-role invariants

Each of three original model HTTP POSTs is preceded by a **separate current
owner broker lease / exact owner project exchange model dependency / model
identity / idle shared-slot check**, and a model-free real `/props`,
`/apply-template`, `/tokenize` native-chat rendering and context-budget check.
All native model/tool effects are durably recorded **before** the corresponding
provider POST or registered tool invocation. Any uncertain stream, missing
current permission, cancellation, wrong file, schema mismatch, repeated
model-provided native tool ID or invalid source history fails closed. No
original effect is retried or substituted by guessed text.

The exact model role sequence is:

* First native source-inspection request: `system`, original `user`, with only
  the single registered AST function advertised as required.
* Second native source-inspection request: a revised **controller-authored**
  `system`, the same original `user`, first original `assistant.tool_calls`,
  the original matching `role=tool`, with only the registered AST function
  advertised again. The model must choose the second distinct user-specified
  file and generate a **different** original provider call ID.
* Final model request: a controller-authored `system`, same original `user`,
  the two exact original `assistant`/`tool` pairs, with no further tools
  advertised. The model must report both actual source facts and the combined
  count; source correctness is judged separately by an original-Git oracle.

The existing `serialize_verified_native_tool_turn` remains one-native-result
only by default. A separate bounded opt-in permits **exactly one previous
completed** provider-native tool pair, but requires independently recovering
and validating that previous response, call ID, argument fragments, tool call,
result, and full original hash-linked prefix before it can be included as
context for the second call. Unknown or incomplete prior tool effects and
non-source-linked IDs remain rejected. The dispatcher likewise permits this
specific opt-in only on the registered read-only Python source inspector;
ordinary single-tool source tests and their strict default remain intact.

## Distinct reproducible genuine Qwen original

The source-frozen challenge is
`scripts/demos/nov29_broker_native_two_source_oneuse.py`. A **separate,
read-only** original Git/tool/role/context/outcome verifier is
`scripts/demos/verify_nov29_broker_native_two_source_oneuse.py`.
The challenge is strictly one-use and requires a new pinned clean detached
Git checkout, a compatible isolated Python and SQLite runtime, a freshly
named private receipt directory, a fresh live Raspi broker reservation and
registered project model lease, and a separately observed idle resident Qwen
inference slot. Neither other workers' dirty source nor previously accepted
originals are used as a writable workspace.

The frozen original user task asks Qwen to inspect these two files **in
order**, using two original source-reader calls: first
`tests/test_native_broker_agent.py`, then
`tests/test_nov29_broker_native_cancel_resume_oneuse.py`.
It asks for the exact top-level test function counts, first original `test_`
function names, and their combined count, all backed by original real tool
results. It does not provide the answers in the model's user instruction.
The independent oracle opens the source files directly from the exact
original Git revision, computes Python AST declaration data without
executing source, and verifies both original tool outputs and final model
text. It separately checks original provider-generated IDs, correct source
paths and SHA-256 values, native tool/function schemas, first/second/final
role order, exact input token budgets, two registered tool call/result pairs,
file-read source events, one finished user turn, and no unauthorized retries,
extra tools or fabricated completion. An accepted controller execution alone
is not independent acceptance of the model's final answer.

Run only if both current external resource controls admit the new original:

```sh
SWAAG_BROKERED_NATIVE_MODEL_URL="$EXISTING_PRIVATE_QWEN_ENDPOINT" \
python -m scripts.demos.nov29_broker_native_two_source_oneuse \
  --repo "$NEW_CLEAN_PINNED_SOURCE" --evidence "$NEW_OWNER_PRIVATE_EVIDENCE" --prepare

SWAAG_BROKERED_NATIVE_MODEL_URL="$EXISTING_PRIVATE_QWEN_ENDPOINT" \
SWAAG_BROKER_NATIVE_TWO_SOURCE_ORIGINAL_ONEUSE=1 \
python -m scripts.demos.nov29_broker_native_two_source_oneuse \
  --repo "$NEW_CLEAN_PINNED_SOURCE" --evidence "$NEW_OWNER_PRIVATE_EVIDENCE" \
  --run --lease-id "$ACTUAL_ACTIVE_SWAAG_THOR_MODEL_LEASE"

SWAAG_BROKERED_NATIVE_MODEL_URL="$EXISTING_PRIVATE_QWEN_ENDPOINT" \
python -m scripts.demos.verify_nov29_broker_native_two_source_oneuse \
  --repo "$NEW_CLEAN_PINNED_SOURCE" --evidence "$NEW_OWNER_PRIVATE_EVIDENCE" \
  --out "$NEW_OWNER_PRIVATE_EVIDENCE/independent-verdict.json"
```

Never replay the `--run` stage after any possible provider effect, even if the
process exits with a failure or the terminal loses connection. Its source
marker and any immutable model/tool events remain protected for forensic
readback. Every model/CPU lease must be released only after the own process
is proven exited; borrowed model services and other workers' resources must
remain running and registered.

## Local HTTP acceptance and limitations

The source tests use a fresh localhost HTTP/SSE test model capable of genuine
first-party streamed native `assistant.tool_calls`, actual registered Python
source reading and an original six-role final request. Tests verify three
model HTTP requests, two actual tool calls and one completed durable session;
strict mode rejects wrong second file, repeated provider ID, uncertain tool,
explicit cancellation after the first tool, and attempts to re-run an
existing original. The default one-tool serializer is tested to continue
rejecting prior completed IDs unless the specifically bounded new option is
present. Local success does **not** establish actual resident Qwen acceptance.

Even a successful real two-reader original remains one tightly constrained
source-task sample, not a statistically meaningful general reliability rate,
proof of cross-worker delegation or automatic long-horizon planning. A
model-generated final answer is independently judged against original Git,
not called correct simply because the provider returned text or a finished
turn. Original private timing, tool files and model results remain only in
the enrolled project's protected Thor receipt; public source receives only
validated aggregate performance and limitations.

The additional negative source tests also demonstrate that an interrupted
second tool-call stream without terminal `[DONE]` never executes a second tool
or receives an invented model response. A truncated final model stream
preserves the two already executed registered source reads, records a durable
provider failure, and refuses a completed turn or automatic regeneration.
Finally, a fake provider that sends a technically valid final answer but omits
the required source-derived counts and names is **rejected** by the separate
Git/AST verifier. That controller response is not proof of answer accuracy.
These failures and the corresponding distinct provider POST counts are retained
in local source test receipts, not presented as real Qwen results.

## Source-only two-step cancellation and continuation

The controller now also exposes two separate **explicitly opted-in** recovery
paths. If a verified first native file read was recorded but there was never
any second provider model request, a fresh process can independently reconstruct
the original first provider-issued call ID and tool result, confirm its
original user/source and current permission, and submit **only** the second
read and final answer. A different path allows the final-only reply when
**both** original source reads completed but no final provider model request
was sent. Both paths require a newly admitted live broker+exchange model
lease and idle inference slot before each remaining provider request. Neither
path reruns an original provider request or registered tool. No prior
`model_request_sent` event is ever silently removed, rewritten or treated as
proof that a request was not transmitted.

First-party local HTTP tests exercised both allowed completions after a real
recorded first or second tool result, including fresh runtime history loading,
exact original hash preservation, and correct assistant/tool role context.
They also deliberately inserted an altered source result, revoked a tool
permission, canceled the first stage, truncated second and final provider SSE
streams, and left an uncertain final POST recorded. All these invalid sources
failed before any forbidden retry. This strengthens the bounded source-only
recovery but **does not prove a real interrupted Qwen two-source sequence**.

## November 29 actual resident Qwen preflight and unavailable inference slot

At frozen Git source revision `2bd4a20f31d57e1db8005841f32f50e623a75401`,
the new two-source original was prepared in a separate clean, isolated Thor
worktree with verified Python and SQLite. Its original Git AST oracle found
**fifteen** top-level test functions in the first file and **ten** in the
second, combined **twenty-five**. The original user request did **not** embed
those answers. The actual resident Qwen server accepted all three native chat
templates without generating any response: original `system/user` context,
`system/user/assistant/tool` second source selection, and
`system/user/assistant/tool/assistant/tool` final synthesis. Its exact
model-free token counts were **506**, **836** and **792** respectively. These
observations are model-free compatibility evidence, **not** provider-native
tool-call execution.

A separately granted Raspi broker lease and matching active project model
registration were in place for the fresh original, but the final `/slots`
preflight observed that the resident shared Qwen inference slot had become
occupied. SWAAG **refused before any original model POST**. There is no
`original_one_use_started` marker, generation receipt, or native source
`tool_result` for this case; it was not relabeled as a passed or failed real
model task. The unused resource lease was released and its service dependency
was deregistered. Other model users, their models and prior immutable SWAAG
originals were not interrupted. **No retry of this denied original was
performed in this authorized turn.** The prepared private original and
model-free preflight evidence remain protected for independent review.

## Deterministic completion acceptance after the real final model response

The two-source controller now checks the final text **before recording a
successful finished turn**. It derives the two exact top-level test declaration
counts and first test names from the two already saved registered AST tool
results. The final model answer must be a **strict JSON object**, with exact
`first`, `second` and `combined_count` keys; `first` and `second` each require
exactly the keys `count` and `first_test`. Values are compared to their
**corresponding original source files**, rather than looking for arbitrary
numbers or function names anywhere in free-form prose. Duplicate keys,
nonfinite numbers, extra fields, swapped source assignments, missing facts or
wrong count types are rejected. The successful or failed evaluation is
persisted as a source-linked `completion_evaluated` event referencing the
original final-model response and both tool-result hashes. This is ordinary
bounded JSON/string/numeric validation, not a second language-model call.

A provider may return a syntactically valid, terminal `stop` response that
omits one or more required source facts. In that case the original model
response is preserved and the evaluator records **`complete=false`**, but
SWAAG does **not** create a successful assistant-message projection or a
`turn_finished` receipt. It raises an explicit source-grounded error and
suppresses any automatic retry of the already-sent provider request. The
independent original-Git verifier separately requires the evaluator's exact
source links and successful verdict in addition to independently confirming
the actual Git-source AST facts. A model answer that merely mentions the right
numbers alongside other contradictions is still outside this deterministic
presence check; it is not a general semantic correctness guarantee.

Local HTTP source tests include a completed provider answer that omits the
required facts, another that swaps both files' results, and others with
unadvertised, duplicated or nonfinite JSON fields. The original final response,
two actual registered tool receipts and `complete=false` evaluation remain
durable, while no successful turn is claimed or replayed. This is a measurable
controller-quality improvement only;
it does not turn the earlier blocked real Qwen two-source original into a
successful live task.
