# November 29: distinct real-agent deterministic source-inspection holdout

The November 29 live manual-source task uses permitted `read_file`,
`list_files` and `calculator` operations. Its recorded first calculator
argument was `16 + 4` despite independently frozen source counts `14 + 5`.
The calculator executed the requested arithmetic correctly; a wrong model
argument is not a calculator failure or independently accepted task result.
Preserve its frozen original, journal and verdict unchanged, including any
later changes to the original task's completion status.

The **separate, newly authorized** source-fidelity holdout uses the existing
SWAAG `python_source_structure` tool to return explicit, deterministic counts
of top-level test function declarations from the same exact two current
source files. This is a different tool and original request, not a replay or
a hidden correction to the prior live model's existing response. It retains
a uniquely named controlled nonexistent file, fresh original user task and
session, source-revision/hash freeze, real registered AST and calculator tools,
no shell or source execution, no writes, model retry disabled, and the
original broker identity, read scope, permission boundaries, run marker and
bounded owned-process watchdog. The independent verifier calls the original
read-only AST event oracle with **explicitly selected** new source paths,
missing path and schema, and refuses to overwrite an older verdict. It
requires actual tool receipts, error recovery, role/message source matching,
consistent completion and exact source-backed final answer.

Implementation: `scripts/demos/nov29_native_ast_fidelity_oneuse.py`,
`scripts/demos/verify_nov29_native_ast_fidelity_oneuse.py`, and
`tests/test_nov29_native_ast_fidelity_oneuse.py`. This demonstration measures
whether the *existing* SWAAG JSON-action controller and resident Qwen model
can use a deterministic registered non-executing source analyzer correctly;
it does **not** prove provider-native function-call item support. The earlier
mock-free original error and final evidence are immutable independent trials.

Use a fresh absolute private evidence directory outside the Git checkout,
the actual source commit, a verified current broker-admitted Thor lease, an
idle-slot read immediately before the model request, and the tested isolated
Python runtime. On Thor explicitly select the already authenticated Raspi
status-read source, never fall back after a failed or denied broker response.
Run only after any other model job has actually ended; no concurrent inference
may be assumed safe. A qualified example:

```sh
python -m scripts.demos.nov29_native_ast_fidelity_oneuse \
  --repo "$CLEAN_SOURCE" --evidence "$FRESH_PRIVATE" --prepare
SWAAG_CORE_DEMO_MODEL_URL="$EXISTING_PRIVATE_MODEL_ENDPOINT" \
SWAAG_CORE_BROKER_STATUS_SOURCE=raspi-ssh \
SWAAG_NOV29_NATIVE_AST_FIDELITY_NEW_ONCE=1 \
python -m scripts.demos.nov29_native_ast_fidelity_oneuse \
  --repo "$CLEAN_SOURCE" --evidence "$FRESH_PRIVATE" --run \
  --lease-id "$ACTIVE_OWNER_BROKER_LEASE"
python -m scripts.demos.verify_nov29_native_ast_fidelity_oneuse \
  --repo "$CLEAN_SOURCE" --evidence "$FRESH_PRIVATE" \
  --out "$FRESH_PRIVATE/independent-verdict.json"
```

Recheck saved original model requests, deterministic source counts,
calculation, completion contradictions, hash-chain integrity, model/tool
elapsed timing and terminal oracle before claiming real task success.
Local tests establish only isolation, correct source selection and no-model
preflight; real acceptance remains separately dependent on an actual run.
