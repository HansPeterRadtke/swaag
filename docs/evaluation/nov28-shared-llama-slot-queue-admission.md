# Shared llama.cpp slot admission: source-backed latency finding and bounded fix

## Actual source evidence, not replayed

The November 28 SWAAG core project conducted three **different**, actual, broker-admitted, one-use read-only agent tasks with a single resident Thor Qwen Coder llama.cpp model, using a native `/chat/completions` adapter. The first completed a real source audit with autonomous error recovery, correct AST-derived calculator result, and a valid completion review; its independent source/original-history oracle passed all sixteen checks. The second and third **failed**: each timed out on its very first model request, with no model response, no tool calls, and independent rejection three of sixteen. Their original append-only, hash-linked sessions are immutable private Nitro evidence and have not been rerun. The third's actual request was verified to contain only 2,048 desired output tokens, unlike the earlier 78,643-token first-request allowance; output headroom reduction alone did not solve the timeout.

Read-only `systemctl show` of the resident model service showed `llama-server ... --parallel 1 ... --ctx-size 262144`. The resident single-slot queue is shared with independently registered Voice Assistant and other concurrent users. Its `journalctl` logs, observed without reading prompts or modifying the service, showed other inference tasks active while SWAAG submitted its two failed requests. The original SWAAG `model_request_sent` event timestamps were **19:44:03 UTC** for the second failed task and **19:57:54 UTC** for the third. Around the first failed request the server was processing a task from approximately **19:43:32 to 19:45:47 UTC**, then another launched and was canceled near the SWAAG deadline at **19:46:44 UTC**. Around the third failed request an existing task was active approximately **19:57:36 to 19:59:23 UTC**, then another launched and was canceled near the SWAAG deadline at **20:00:35 UTC**. Thus about **one hundred seconds** and **ninety seconds**, respectively, passed between the SWAAG request event and the server freeing the earlier slot. The server logged positive decoding work on the subsequent task before cancellation, including about one hundred ninety and two hundred twenty-four decoded tokens in the sampled log ranges. This is strong supporting evidence that much of each failed request's approximately one-hundred-sixty-second deadline was consumed by queue contention **before** it could receive a completed action. The server's task identities were not directly linked to client-side request IDs, so exact ownership of individual server task IDs and the entire cause of every timeout remain unverified. It would be incorrect to call these an isolated full speed benchmark or prove that only queueing caused the errors.

A further independent cross-host evidence check compared the original,
hash-linked SWAAG `model_backend_activity` samples with the separately
retained server-side journal. The very **first** backend sample, approximately
fifty milliseconds after each failing client request began, recorded the
**same active earlier server task identity** as the server log, and the slot
was already busy. This verifies actual contention at the observed request
boundary, rather than only overlapping timestamps. Later samples tracked
the subsequent server task identities, but the provider did not expose a
request ID cryptographically or semantically joining those later tasks to
SWAAG's exact HTTP request. Keep that limitation; do not fabricate request
ownership or claim exclusive model access from a broker RAM/CPU lease. The
private correlated source reports and both original session hashes are
retained separately from public documentation, without original prompts.

SWAAG's existing `BackendActivityMonitor` correctly discloses `request_attribution=backend_only`: its `/slots` counters show progress of **some server generation**, not necessarily the SWAAG caller. Prior to this change, the client could treat that backend-wide progress as evidence sufficient to keep its local watchdog alive, although the absolute generation deadline still enforced a final stop. An active server slot, logical RAM/CPU resource-broker reservation, or model process health is **not** evidence that a specific model request has started inference or will finish. The two original failed one-use runs recorded `ReadTimeout` and `model_unavailable`; they did not receive usable model outputs and were independently rejected.

## Distinguish a genuine absolute model-generation deadline from service failure

The two original failed tasks also exposed a separate SWAAG failure-classification
problem. The client raised a normal transport `ReadTimeout` when its own
absolute generation deadline expired; the controller's generic transport
classifier then recorded a transient `model_unavailable`, even though actual
server logs showed processing and partial generation. This masks the
operational distinction between an unreachable backend and a healthy but
queued/slow/nonterminating model task. The source now raises a distinct,
backwards-`ReadTimeout`-compatible `ModelGenerationWallTimeout` for the
**absolute** generation-wall limit. Unlike a generic network outage, this
outcome means the HTTP model request may already have reached the provider
and any partial response is **not** a committed valid action. The controller
records the exact original error category, `model_http_request_sent=true`,
`completion_result_verified=false` and `automatic_retry_suppressed=true`,
then fails rather than automatically sending the same uncertain effect again.
Ordinary connection failures and transport timeouts remain classified under
the preexisting temporary-unavailable path. Previous frozen original journals
are not rewritten, replayed or relabeled as new-model tests. This classification
change does not guarantee that the provider stops generating, nor that the
shared llama.cpp slot becomes available immediately after client cancellation.

A real local loopback HTTP fixture emits an indefinitely open, fake
server-sent stream with transport keepalives, exercising the absolute wall
watchdog; the correct typed failure occurs without any resident-model request.
A separate controller test verifies the persisted failure event, original
request presence and absence of implicit provider retry even if the configured
generic model retry count permits multiple attempts. Broader existing
streaming, preemption and history tests must be rerun before publication.

## Verified conservative mitigation

An optional `model.llama_cpp_idle_slot_wait_seconds` setting is added, **off by default**. When explicitly enabled for a known llama.cpp model provider, SWAAG starts a bounded, read-only activity monitor and requires a recent, structurally valid `/slots` report that has at least one `is_processing=false` slot **before** opening any model HTTP request. If every slot is busy, the sample is stale or unsupported, or the period is exhausted, the client refuses admission with a distinct `ModelBackendSlotAdmissionError` carrying `network_request_sent=false`. The runtime records a durable `model_call_failed` with `model_http_request_sent=false`, no response or tool effect, and **no implicit retry** for that known pre-dispatch refusal; the caller may schedule an independently authorized, fresh task instead of treating a refused admission as an uncertain provider result. An actual cancellation during pre-dispatch waiting aborts before sending. The bounded wait is separate from and **does not consume** the actual model generation wall deadline. This does not wait for or restart a shared model service, stop another user, or bypass the broker. It cannot provide an atomic exclusive-slot guarantee: another client may race into the apparently idle slot immediately afterward.

An additional **read-only, actual resident Thor `/slots` probe** exercised the
same new admission algorithm with no model HTTP POST, correctly observing one
idle slot and recording that such a sample was **not** an exclusive
reservation and did **not** prove request-local progress. The private receipt
is retained alongside the previous original model sessions; no new model
inference was performed by that probe.

Local HTTP-server tests cover a busy one-slot backend, refusal before POST, unverifiable or unsupported backend fail-closed behavior, cancellation, a busy-to-idle transition followed by exactly one permitted request, unchanged default direct dispatch, input validation and durable no-effect failure without automatic retries. Additional existing model supervision, streaming, preemption, schema, history and native role tests must be run before claiming publication. No genuine backend inference acceptance has been completed for this new optional preflight; the next owner-authorized, broker-admitted independent one-use benchmark must exercise and measure it under realistic shared load. A successful unit test or idle snapshot is **not** a demonstrated fix for unpredictable resident-model latency or a general task-completion guarantee.
