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

As of this source document's initial creation, the previously verified real E
full two-tool task took 18.085 seconds with fourteen of fourteen source
checks passed, but it did not deliberately stop before final generation.
That historical provider effect is consumed and is not replayable. No claims
of general SWAAG agent reliability or multiworker delegation follow from a
single accepted task. Keep all raw private model streams, original user
text, exact lease tokens and source histories out of public Git.
