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

## Actual accepted broker-admitted Qwen Coder holdout

On November 29 the separately prepared original source revision
`3fdd67b7108f9d19eb5abaee2e5bcb76b9dd355f` was run once against the
existing resident Thor Qwen Coder model, with one active separately reserved
Raspi resource-broker lease, the verified idle inference slot, private frozen
read-only tool configuration and isolated Python 3.13 / SQLite 3.53.1.
The full original user text, manifest, source file hashes, read-only
configuration, executed model/tool requests, response/turn hash-chain,
console, exact run receipt and independently written immutable verdict are
retained under this owner's private project receipt directory at
`/data/var/swaag-benchmarks/owner-20261128-swaag-core/receipt-CALTASK_9fdc0b506a682900c8e3/real-native-ast-fidelity-new-once`.

The real model selected four permitted tools: one deliberate
`python_source_structure` call on the frozen nonexistent file, producing the
actual `FilesystemError`, then two successful model-selected source-inspection
calls on the two real pinned Python test files, then a `calculator` call with
`14 + 5` returning **19**. The source inspection counts and first function
names matched independent Python AST parsing of the original Git blob hashes.
No shell execution, browser action, file write, account access, or repeated
failed tool call occurred. The original source journal records **404** events
and eight actual model request/response pairs, all with original native
`system`/`user`/`assistant` roles rather than fabricated provider tool IDs.

The real process exited zero after **229.648 seconds**. The independently
executed read-only verifier checked all fourteen original source, permission,
model/tool, controlled error, recovery, calculator, final answer and completion
criteria: **`verified_first_pass`, 14 of 14 passed**. The original model's
first legacy-flat completion evaluation was contradictory and correctly
rejected; a later model evaluation gave a consistent accepted final result.
No source result or model request was replayed, no incomplete first review
was converted into an artificial success, and the previously failed separate
manual-source experiment remains explicitly failed. The eight provider-
reported input-token counts were 3,974, 4,610, 5,580, 6,334, 6,673, 5,838,
6,882 and 5,857. Actual model-response elapsed seconds were 30.248,
22.532, 24.919, 23.376, 48.950, 16.466, 40.740 and 18.066. All four
actual tool calls individually took under 0.04 seconds; the aggregate
elapsed time is dominated by model responses rather than tool execution.

This is **one real, independently accepted, bounded core-agent source task**.
It is not evidence of reliable performance on arbitrary work, a controlled
same-input latency benefit over the manual-read trial, autonomous delegation
through multiple real workers, or provider-native `assistant.tool_calls`
execution. The exact shared model state differed between runs, and the AST
tool changed both the source context shape and the model instructions.
Preserve both original outcomes separately and quantify broader reliability
with additional distinct, authorized, independently source-backed tasks.

## Independent process reconnect, history and corruption refusal

After the successful process exited, a fresh, independent **SWAAG CLI**
`history replay` invocation (with its full original session identifier)
reconstructed one turn with ten ordinary/source-linked message entries from
the original **404** immutable source events, without contacting Qwen or
re-executing any tool. All event hash links were independently verified.
A separately modified original `tool_result` payload copy was deliberately
injected into the in-memory event verifier; it rejected the mutation. The
original persisted journal SHA-256 was byte-identical before and after the
fresh CLI read and corruption check. Private source-backed summary:
`accepted-ast-recovery-and-tamper-audit.json` in the exact owner receipt.
This supports retained history and tamper detection for this accepted run;
it does not prove automatic safe resumption of an uncertain live model POST.
