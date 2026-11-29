# SWAAG native two-source batch F: controlled stop and separate-process recovery

This is a **distinct** one-use experiment after the real, independently accepted
original Qwen two-tool E result. It is not a replay or an extension of the
original E model request. F exercises the gap that E did not test: a deliberate
stop **after both real native source tools have completed** but **before** any
final-model provider POST, followed by a new OS process under new and distinct
explicit owner/broker authority. The original input and sources are frozen
before any provider request.

The first, source-only task calls the advertised registered
`python_source_structure` exactly twice in one original native Qwen response:
`tests/test_workers.py` then `tests/test_history_goal_reuse.py`, which contain
15 and 9 top-level test functions respectively at the baseline used for the
local source tests. The final answer must correctly map each source's first
top-level test name and count and return the combined 24 under the original
strict JSON format. Expected counts are a separately parsed, Git-pinned AST
oracle, not present in the original user request. The tool only reads and
parses bounded source; shell, Python execution, writing, browser, external
accounts, cross-worker authority and voice/Android interfaces are excluded.

Code: `scripts/demos/nov29_native_batch_two_source_F_pause_once.py`.
Independent source verifier:
`scripts/demos/verify_nov29_native_batch_two_source_F_pause_once.py`.
Source-only test:
`tests/test_nov29_native_batch_two_source_F_pause_once.py`.
The original can be prepared only from a clean detached Git source with a
fresh protected evidence directory. Both files must survive the existing
privacy redaction **byte-for-byte** for source history verification; any
credential-shaped source text that would be redacted is rejected **before**
freezing the original. The earlier local test using a different source with a
synthetic credential-shaped URL demonstrated this necessary boundary: the
source ledger correctly refused to equate redacted persisted read text with
the original Git bytes. We did **not** disable or weaken redaction.

The first authorized process requires a broker lease, matching Raspi
project-exchange shared Qwen dependency, a checked idle shared inference slot,
fixed source and explicit opt-in, and executes *at most* the first model POST.
After that original response and exactly two real registered file reads it
uses the cancellation hook to refuse the final model POST, writes one-use
session/initial-stage evidence, exits and releases its own lease. The original
one-use request must never be repeated regardless of partial provider effects.

The continuation runs in an actual different operating-system process after
verifying the immutable original Git and entire stored source-journal prefix.
It requires a **different** live broker lease, separate project registration
and checked current model slot before attempting final generation, plus a
separate explicit final-only opt-in. It builds native
`system, user, assistant, tool, tool` roles from the original two provider IDs
and real source results, not newly invented calls. It cannot execute either
tool again, replay the initial model response, or reissue an already-sent or
uncertain final provider request. Original journal-prefix hashes, event
order, original and continuation PIDs/lease identities and actual model/task
timings are retained in private owner evidence.

Separate first and second terminal/process steps, after `--prepare`:

```sh
SWAAG_BROKERED_NATIVE_MODEL_URL="$PRIVATE_REGISTERED_QWEN_ROOT" \
SWAAG_NATIVE_BATCH_F_FIRST_ORIGINAL_ONCE=1 \
python -m scripts.demos.nov29_native_batch_two_source_F_pause_once \
  --repo "$NEW_FROZEN_GIT_SOURCE" --evidence "$NEW_PRIVATE_F_ORIGINAL" \
  --run-first --lease-id "$ACTIVE_INITIAL_OWNER_LEASE"

# Only after the original first process has exited; release its exact
# completed broker lease. Register a FRESH owner model lease/dependency.
SWAAG_BROKERED_NATIVE_MODEL_URL="$PRIVATE_REGISTERED_QWEN_ROOT" \
SWAAG_NATIVE_BATCH_F_FINAL_ONLY_NEW_OWNER_LEASE=1 \
python -m scripts.demos.nov29_native_batch_two_source_F_pause_once \
  --repo "$NEW_FROZEN_GIT_SOURCE" --evidence "$NEW_PRIVATE_F_ORIGINAL" \
  --resume-final --lease-id "$NEW_ACTIVE_FINAL_OWNER_LEASE"
```

The final verification is read-only and source-bound. Its eighteen checks
combine the established fourteen original model/tool/source/git/role/final
acceptance checks with four additional invariants: the first process
**actually** stopped after two registered reads and no final POST, the exact
pre-final source-journal prefix remains byte-for-byte unchanged after
continuation, the original and final stages used different OS PIDs and owner
broker leases, and continuation caused no duplicate provider/tool effects.

```sh
SWAAG_BROKERED_NATIVE_MODEL_URL="$PRIVATE_REGISTERED_QWEN_ROOT" \
python -m scripts.demos.verify_nov29_native_batch_two_source_F_pause_once \
  --repo "$NEW_FROZEN_GIT_SOURCE" --evidence "$NEW_PRIVATE_F_ORIGINAL" \
  --out "$NEW_PRIVATE_F_ORIGINAL/independent-verdict.json"
```

A passing local fake-provider SSE test with **two genuinely different child
Python processes** verifies positive end-to-end resumed output, complete
read-only original verification and the no-replay boundaries. Negative
source-only cases cover the same lease for two stages, a final provider
stream without `[DONE]`, an altered source journal between processes, an
incomplete first native provider response, and a source containing a
credential-looking URL that would be redacted in persisted history. A mock
or synthetic provider does **not** count as a completed resident Qwen
recovery demonstration. The results of any real F run must be reported only
when independently reconstructed from its original private source events.

## Actual real Qwen F outcome and independent readback — 29 November

**Verified outcome: FIRST accepted interrupted two-tool native workflow with
a fresh separate-process final-only continuation.** The original was
prepared and source-frozen on clean Git revision
`a90861ed868fcc2fea28d86a13c57d27327d2f96`, using the two permitted
Python test source files above. The original Git source oracle contained
**15** and **9** top-level test functions, whose first names were respectively
`test_multiple_workers_have_independent_durable_sessions` and
`test_same_task_reuses_derived_history_after_raw_overflow`. The original user
request did **not** include these counts or names. The correct combined
strict-JSON answer was **24**.

The owner broker independently admitted and registered the **first** Qwen
source request only after checking the original source, the model's actual
native chat-template/token budget and an idle single inference slot. One
actual resident `qwen3-coder-30b-a3b-instruct-q4-k-m` model response returned
two distinct provider-issued `python_source_structure` calls IN ONE native
response. SWAAG executed both through the real registered permissioned
read-only file/AST tools. The original process deliberately canceled after
the two `tool_result` events; its durable original journal recorded **one**
model request/response, two actual source tool results and **no** final
model request, and the process exited successfully. Its exact broker lease
and temporary shared-model dependency were then released.

A read-only CLI independently reopened that original session, verified both
source results and the unchanged hash-linked journal prefix, and reported
`source_eligible_requires_fresh_admission`. An actual **second operating-system
process** used a separately granted and registered, different owner broker
lease, after a new idle-slot check, to send the **never-sent final** model
request only. It reused the original provider-generated native IDs, exact
`assistant.tool_calls, tool, tool` role items and two real tool results without
repeating the initial model request or either tool. Its strict JSON answer
passed the original source-fact evaluator and the final process exited zero.
The second lease and model dependency were independently released.

| Actual source-backed measurement | Observed F original |
| --- | ---: |
| Initial process own elapsed | **27.386 seconds** |
| Separate final process own elapsed | **18.307 seconds** |
| Original model requests across both processes | **2** |
| Original provider-native function calls | **2**, distinct IDs |
| Actual registered source-tool executions | **2**, not repeated |
| Actual file-read requested/result event pairs | **2** |
| Native first/final message roles | `system,user` / `system,user,assistant,tool,tool` |
| Exact backend native input tokens | **672** first / **1,542** final |
| Provider-reported completion tokens | **143** first / **49** final |
| Model request-to-response event intervals | **21.459 / 13.212 seconds** |
| Source-tool call-to-result event intervals | **0.037 / 0.026 seconds** |
| Independently recomputed original acceptance | **18 / 18 passed** |

The two process durations are not a single continuous task duration; time
between their executions and external lease changes is deliberately excluded
from those measurements. The model event intervals include observed model
request/response transport and may reflect current scheduling or contention;
no unmeasured component or population latency distribution is invented.

After both processes exited, the independent original read-only verifier
checked the exact frozen Git blobs, tool schema/permissions, both original
native provider IDs, original file-read source bytes and AST declarations,
full event-chain hashes, both model role sequences and bounded input tokens,
correct strict JSON answer, unchanged pre-final journal prefix, distinct
process IDs, **different** real registered broker leases and the absence of
any repeated tool effect. Its stored verdict is `verified_first_pass`, all
**eighteen** checks positive. A separate fresh read-only CLI check then
confirmed the now-completed original is **not eligible for any further final
request**, with its complete journal SHA unchanged. The protected exact
manifest, one-use markers, first/final result receipts, logs and original
session/independent verdict are retained privately in the enrolled SWAAG
project receipt, not in this public source tree.

The first-party local HTTP negative tests independently covered a changed
original journal before final, incomplete initial native SSE stream, missing
new final lease, redaction-bearing source exclusion and an incomplete final
model response that must never be retried. These local tests supplement the
real accepted interruption, but do not prove crash recovery when a model
request has **already** been sent with an uncertain provider effect; such a
request remains strictly non-replayable. Nor does one successful two-tool
source task establish arbitrary native multi-tool catalog support,
statistically meaningful reliability or real cross-worker delegation.

The earlier independently accepted real E full two-tool task took 18.085
seconds and passed fourteen of fourteen separate source checks, but did not
exercise an intentional interruption. E and F are different source-frozen
originals; neither historical provider effect may be replayed. Keep raw
private model streams, source transcript, live lease IDs and exact provider
function IDs outside public Git and website materials. Only verified,
public-safe facts may be handed to the one shared sales/website worker;
external publication or account activity requires separate authorization.
