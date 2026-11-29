# Separate Qwen provider-native scoped AST source inspection — one-use acceptance

This is a new, independently identifiable read-only provider-native SWAAG
original task. It is **not** a retry of the accepted November 29 Qwen
`calculator(17 + 25)` original, a retry of a denied older probe, or a silent
replacement of a failed JSON-action task. The new source targets exactly the
currently published `tests/test_native_broker_agent.py` test file. The model
must choose and invoke **one real registered `python_source_structure`** tool,
inspect that permitted source and accurately report the top-level `test_`
declaration count and first exact declaration name from the actual original
file. These facts are not disclosed in the user-facing model prompt.

The source is `scripts/demos/nov29_native_broker_ast_original_oneuse.py`;
its separate independent source/event oracle is
`scripts/demos/verify_nov29_native_broker_ast_original_oneuse.py`.
The scenario freezes the actual clean Git source revision, original source
blobs, registered tool schema hash, fixed input text, model configuration,
allowed filesystem read root, and original Python AST-derived oracle **before
any model HTTP POST**. No shell, source execution, filesystem write, browser,
account, arbitrary internet tool or delegate is granted. Registered source
inspection reuses the built-in permission-checked `read_file` route and records
its original file-read source events. Side-effect permission is disabled.

The model target is the existing resident Qwen Coder alias at the **numeric
private URL supplied only through the process-local**
`SWAAG_BROKERED_NATIVE_MODEL_URL` environment setting. The public source
never contains the owner's private overlay network address. Every model POST
is preceded by a separate current Raspi broker lease/owner/expiry check,
verified model identity, original caller cancel authority, an idle one-slot
observation, and the existing model-free `/props` + `/apply-template` +
`/tokenize` source budget verification. The original model request is journaled
before sending. A completed native provider `assistant.tool_calls` response
must carry its actual call ID and JSON input. A matching actual `tool` message
and accepted final assistant response are required. No original provider
request or tool action is replayed after an uncertain effect. Idle slot
observation does not reserve exclusive service access against other callers.

Run only from a **new** source-pinned, clean detached checkout, preserving the
previous successful calculator trial's exact original source and evidence,
with its own isolated runtime and a fresh owner-private evidence directory:

```sh
SWAAG_BROKERED_NATIVE_MODEL_URL="$EXISTING_PRIVATE_MODEL_ENDPOINT" \
python -m scripts.demos.nov29_native_broker_ast_original_oneuse \
    --repo "$FRESH_CLEAN_SOURCE" --evidence "$NEW_PRIVATE" --prepare
SWAAG_BROKERED_NATIVE_MODEL_URL="$EXISTING_PRIVATE_MODEL_ENDPOINT" \
SWAAG_NOV29_BROKERED_NATIVE_AST_ORIGINAL_ONEUSE=1 \
python -m scripts.demos.nov29_native_broker_ast_original_oneuse \
    --repo "$FRESH_CLEAN_SOURCE" --evidence "$NEW_PRIVATE" --run \
    --lease-id "$NEW_ACTIVE_OWNER_THOR_BROKER_LEASE"
SWAAG_BROKERED_NATIVE_MODEL_URL="$EXISTING_PRIVATE_MODEL_ENDPOINT" \
python -m scripts.demos.verify_nov29_native_broker_ast_original_oneuse \
    --repo "$FRESH_CLEAN_SOURCE" --evidence "$NEW_PRIVATE" \
    --out "$NEW_PRIVATE/independent-verdict.json"
```

The new independent verifier reopens **original Git blobs**, counts AST
function declarations without executing source, validates the original
provider-issued native function ID/arguments, real read-only scoped file
result, original source SHA, file-read events, exact two-role and four-role
model requests and token receipts, original session hash chain, final answer
count **and exact first function name**, and absence of retries or any extra
tool. It refuses a merely plausible or completed text answer that omits
required source facts. A passing source fixture proves its own source
contracts only: it does not establish real Qwen success. A real run requires
a completed process and a separately passing original-source oracle.

The source tests include a fresh local HTTP/SSE fake-provider generation
sequence using the actual registered AST tool and durable HistoryStore. That
simulated provider returns a count but deliberately does not include the
required first function name. The independent oracle therefore **rejects**
its final answer instead of inventing verified success. This is a deliberate
negative acceptance check; it is not a failed live Qwen result.

All original trial requests, source hashes, transcripts, timestamps, model
usage and source event journals must remain owner-private under the exact
project receipt on Thor. The experiment does not change the normal SWAAG CLI
or the separate Voice Assistant project.
