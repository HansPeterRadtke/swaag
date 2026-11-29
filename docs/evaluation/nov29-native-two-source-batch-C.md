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
