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
