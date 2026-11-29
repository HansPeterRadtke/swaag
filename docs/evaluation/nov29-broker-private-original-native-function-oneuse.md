# Strict broker-admitted Qwen-native function selection: separate, one-use acceptance

The **ordinary SWAAG controller remains the existing JSON-schema action agent**.
The existing `execute_native_readonly_loopback_once` and its round-trip and
recovery functions remain numeric localhost-only. They do not gain shared-host
permission by changing their caller's configuration, inventing tool IDs or
setting a regular model flag.

A new **explicitly opt-in** experimental adapter in
`src/swaag/native_broker_agent.py` supports exactly the present resident Thor
Qwen Coder alias on the numeric private endpoint `http://10.8.0.7:14833`.
The one-use source is `scripts/demos/nov29_native_broker_original_oneuse.py`;
the independent, read-only source/hash/event oracle is
`scripts/demos/verify_nov29_native_broker_original_oneuse.py`.
This is a **different original user request** from previous denied or busy-slot
probes and from the November 28 / 29 JSON-action read-only demonstrations.
It must never replay one of their model requests or replace prior verdicts.

## Authority and transport

Before either model HTTP request, the adapter independently queries the
existing trusted Raspi resource broker over strict-host-key, batch-mode SSH.
It requires the exact currently active unexpired lease ID owned by
`owner-20261128-swaag-core`, enough real expiry headroom for the configured
hard model-generation deadline, a first-party `LlamaCppClient`, the exact
resident Qwen model identity and a current idle verified `/slots` sample.
An idle slot is **advisory, not an exclusive backend reservation**; if another
consumer enters after inspection, the result is uncertain and is never
claimed as exclusive or silently retried. Any missing, refused, queued,
wrong-owner, expired or malformed broker record, unverified slot, changed
model, revoked permission or unavailable cancellation callback fails closed.
These checks do not stop or evict other consumers, alter their model or
change the resource broker.

The first-party streaming client adds a separate
`private_broker_admitted_only` transport option. The default behavior and
existing private-loopback-only contract remain intact. The separate direct
transport accepts only numeric private nonlink-local HTTP destinations;
**the higher-level adapter further pins the exact owner Qwen endpoint**.
There is no HTTP proxy, environment routing, bearer credential or redirect.
For every original provider SSE stream, SWAAG validates terminal `finish_reason`
and `[DONE]`, real provider tool ID, original bounded JSON argument fragments,
exact registered function name and schema, immutable model-request event,
permissioned execution result, and original source event hash chain.
The model-free `/props`, `/apply-template`, `/tokenize` sequence checks actual
native role and function rendering and exact server token count **before**
each generation request. The second request carries genuine OpenAI-compatible
`system`, `user`, `assistant.tool_calls`, and matching `tool.tool_call_id`
messages and offers no further callable tools.

The sole permitted original tool for this acceptance is SWAAG's registered
pure `calculator`, with both stateful and side-effect tools disabled. The
frozen user asks for the actual registered result of `17 + 25` (expected 42).
This is not a general internet, browser, filesystem-write or shell agent
permission. The permit does not grant future sessions or arbitrary models
access. The first real model request is durably saved before sending; the
real tool result cannot be repeated across interrupted or new processes.
If second model admission fails **after a real original tool completed**,
the first model and tool are not replayed; the existing source history stays
available for separately reviewed recovery. The shared broker adapter does
not yet independently implement such resumed final inference.

## Frozen run and independent acceptance

A new clean detached source checkout is needed on Thor, separate from the
protected November 29 source worktree still awaiting independent review.
Do not alter or remove that earlier checkout. Use its own new isolated Python
runtime with SQLite >= 3.51.3 and the existing package dependencies. Prepare
and run as *separate* steps in a freshly named owner-private evidence folder:

```sh
python -m scripts.demos.nov29_native_broker_original_oneuse \
  --repo "$NEW_CLEAN_SOURCE" --evidence "$NEW_PRIVATE_EVIDENCE" --prepare
SWAAG_NOV29_BROKERED_NATIVE_ONEUSE=1 python -m scripts.demos.nov29_native_broker_original_oneuse \
  --repo "$NEW_CLEAN_SOURCE" --evidence "$NEW_PRIVATE_EVIDENCE" --run \
  --lease-id "$ACTUAL_VERIFIED_OWNER_THOR_BROKER_LEASE"
python -m scripts.demos.verify_nov29_native_broker_original_oneuse \
  --repo "$NEW_CLEAN_SOURCE" --evidence "$NEW_PRIVATE_EVIDENCE" \
  --out "$NEW_PRIVATE_EVIDENCE/independent-verdict.json"
```

The verifier independently loads frozen original Git blobs and source hashes,
the advertised function schema, exact original user text, real provider model
request and stream fragments, model-issued tool call ID, original tool
invocation/answer, matched native final messages, exact budget receipts,
terminal final response and all durable event hashes. It also reports source
latency/token receipts, and refuses ambiguous or replayed evidence. Only an
actual complete, independently accepted outcome qualifies as genuine native
provider function calling. A passing synthetic/loopback test or a run that
exits zero without accepted source evidence does not qualify.

All original requests and private model/event logs remain in the owner-only
`/data/var/swaag-benchmarks/owner-20261128-swaag-core` receipts on the host.
Only non-sensitive source code, tests and accurate aggregate results go into
Git. Keep original user instructions, other workers, third-party model
consumers and the prior accepted/rejected demonstrations untouched. No voice,
Android, ASR/TTS, website, publication or account changes belong to this run.

## Model-free source acceptance

Tests use a fresh private localhost fake-provider HTTP/SSE server for the
*generation* stage and actual SWAAG registered tool and HistoryStore, plus
separate strict broker admission tests for active/denied/wrong-owner/expired
leases, single idle-slot requirement, cancellation, no-proxy direct private
transport, exact roles, source event IDs and no-replay. These tests do not
contact Qwen or prove a live model's actual native function emission. The
previous one-use real Qwen attempts remain historically separate.
