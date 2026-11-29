# November 29 separate, real-model SWAAG reliability challenge

This is a new, independently identifiable developer acceptance attempt. It is
**not** a replay or a reclassification of the November 28 source-backed
trial, and its new model request must not reuse any previous one-use evidence
folder or historical provider effect.

The source is `scripts/demos/nov29_native_reliability_oneuse.py`. The dedicated
independent verifier is
`scripts/demos/verify_nov29_native_reliability_oneuse.py`. Both reuse the
existing original, tested, broker-gated `nov28_core_agent_oneuse` implementation
without changing the old task, receipt, immutable original model events or
source oracle. The variant changes only the immutable original input: the
current source-backed native-provider tool ID tests and the uncertain HTTP
transport no-replay tests, plus a distinct intentionally nonexistent file.
The task requires a real FilesystemError, model-observed recovery via a
real directory listing, two genuine source reads, a genuine calculator result,
source-linked final answer, native user/assistant request roles and
independently reconstructed event hashes. No files can be written by model
tools; read-only file inspection and the pure calculator are the only granted
actions. The real-model controller remains the existing JSON-schema action
path; provider-native `assistant.tool_calls` are **not** demonstrated by this
challenge. Actual live Qwen-native function-calling is a separate gap.

Host portability correction: the original November 28 runner read the broker
through `/data/bin/resource-broker status`, which works on a host with the
appropriate wrapper but is unimplemented on Thor. A selected call on Thor
failed before `.one_use_started.json` was written or any model HTTP send. That
failed original preflight is retained in the private receipt and is not a
model failure. The runner now supports an **explicit, preselected**
`SWAAG_CORE_BROKER_STATUS_SOURCE=raspi-ssh` which calls the existing trusted
`ssh` alias `raspi` in batch mode with strict known-host checking and obtains
the authoritative live `resource-broker status` over the authenticated
control plane. Its default remains `local`; it never automatically falls back
from a failed command, timeout, invalid broker JSON, denied lease, mismatched
owner or expiry. A second attempt must start with separately frozen source
and evidence, not overwrite the failed preflight. Source tests cover these
fail-closed cases. This transport improvement does **not** grant a lease.

Only a fresh run, admitted by a current Raspi Thor resource lease and exact
model identity, can qualify. The one-use process marks its evidence path
consumed before any model send; a possible send must never be retried or
quietly rerouted. The task is pinned to the exact checkout revision, source
hashes, tool config and original input bytes. It cannot replace a previous
failed verdict or claim that merely preparing the task proves agent success.

Use these commands from the exact clean, current repo with its correctly
configured Python environment, process-local numeric private
`SWAAG_CORE_DEMO_MODEL_URL` and an independently verified Thor lease:

```sh
python -m scripts.demos.nov29_native_reliability_oneuse \
  --repo "$CHECKOUT" --evidence "$NEW_PRIVATE_PATH" --prepare
SWAAG_CORE_BROKER_STATUS_SOURCE=raspi-ssh \
SWAAG_NOV29_NATIVE_RELIABILITY_NEW_ONCE=1 \
  python -m scripts.demos.nov29_native_reliability_oneuse \
    --repo "$CHECKOUT" --evidence "$NEW_PRIVATE_PATH" --run \
    --lease-id "$ACTIVE_THOR_LEASE"
python -m scripts.demos.verify_nov29_native_reliability_oneuse \
  --repo "$CHECKOUT" --evidence "$NEW_PRIVATE_PATH" \
  --out "$NEW_PRIVATE_PATH/independent-verdict.json"
```

The original server currently has one generation slot shared with other
agents. The broker lease alone does not guarantee the slot is idle: read the
resident `/slots` status shortly before the model call and decline without
sending when another consumer is active. The original runner's setup uses
`/v1/models`, checks source identity and disables automatic model retries;
it does not independently acquire exclusive inference-slot ownership.

Test the new variant without contacting the model using
`python -m pytest -q tests/test_nov29_native_reliability_oneuse.py`
plus the existing native protocol, history, permission and recovery suites.
Record actual elapsed response/tool times and accepted/rejected independent
checks only after a genuine completed model process. No marketing claim or
external publication follows from this protocol alone.

## Genuine Qwen source-backed run, separately rejected by independent oracle

The new one-use run used the real resident Thor Qwen Coder model, a verified
active Raspi resource lease, clean source revision
`3305636e4576bbdcc0819e01360948f718a05cce`, current installed isolated
Python 3.13 / SQLite 3.53.1, and only the configured registered `read_file`,
`list_files` and `calculator` tools. Private exact original Git hashes,
configuration, input, model requests, completion and tool receipts remain in
the receipt-bound owner-only evidence directory at
`/data/var/swaag-benchmarks/owner-20261128-swaag-core/receipt-CALTASK_9fdc0b506a682900c8e3/real-native-reliability-new-once-v2`.
The separate earlier failed **broker-wrapper** preflight had no one-use marker
and no inference send and is preserved independently; neither run was replayed.

The actual model completed nine request/response pairs and selected five real
tool calls in 359.912 seconds. It deliberately tried the specified missing
file, obtained a real `FilesystemError`, recovered with a model-selected
`list_files` on `tests`, then performed two exact source reads. It used the
actual calculator with **`16 + 4`**, returning the arithmetically correct
result for that *wrong* input. Independently frozen Python AST source counts
were **14** and **5** and required `14 + 5 = 19`. The first result was not
corrected in the final answer. Thus the arithmetic engine worked, but the
model's source interpretation and final result failed the task requirement.

The independent source-revision/Git-blob, durable hash-chain, request-role,
actual tool ID, timing and final-answer verifier rejected the outcome with
**14 of 16** checks passing; the two failed checks are
`real_calculator_result_after_reads` and `accurate_supported_final_answer`.
Both of the model's completion-review claims had a contradiction, and the
controller conservatively recorded `complete=false` for each rather than
accepting the unsupported claim. The process exited zero and retained a
`turn_finished` source event, which proves process/historical accounting, not
an independently accepted developer task.

Individual observed completion elapsed seconds, in request order: 27.418,
26.968, 32.257, 34.599, 39.747, 43.090, 32.513, 64.627 and 52.270.
Model-reported input token counts: 14,408, 15,069, 17,983, 21,332,
23,521, 23,949, 19,093, 24,158 and 19,118; these are provider-reported,
not independently re-tokenized usage. Each actual tool receipt took less
than 0.06 seconds. None of the five model-invoked tools had write,
browser, shell or external-account authority. The model transport still uses
SWAAG's established JSON-schema action controller and native conversation
`user`/`assistant` roles, **not** provider-native `tool_call_id` objects.

This is not a failed calculator arithmetic test, not a clean end-to-end agent
success, and not evidence of a native provider function-calling demonstration.
The separate November 29 AST-tool fidelity trial addresses the specific
source-counting model limitation with a deterministic registered inspector,
while preserving this original failure verbatim. Results from a newer model
or different tool configuration must be reported as distinct non-causal task
runs, never silently substituted into the original verdict.
