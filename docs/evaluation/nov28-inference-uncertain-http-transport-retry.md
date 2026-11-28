# SWAAG core: never replay an uncertain model inference after a transport failure

SWAAG previously retried `requests.ReadTimeout`, `requests.ConnectionError`,
and temporary upstream HTTP statuses on a **model-generation** call using the
same generic `model_service_unavailable` classifier used by safe,
idempotent model metadata/tokenizer probes. That classification is too
optimistic for an inference POST. A broken stream, proxy 503/504, lost
connection or client read timeout can occur **after** a server has accepted
the request, prefilling/decoding, or generated an incomplete answer. No
provider request-ID matching guarantee existed to prove absence. Replaying
those original effects automatically can duplicate work, waste the shared
inference slot or apply an uncertain future tool action twice.

The core now distinguishes *operation purpose*. The existing
`model_service_unavailable` classifier stays unchanged for idempotent
read-only discovery, health and tokenizer operations, so their existing
bounded connection/timeout recovery still works. A separate
`model_inference_transport_effect_uncertain` classifier applies only inside
the real **model-completion send** exception branch. It treats general
`requests.RequestException` failures, including read timeouts, incomplete
streams, socket loss and HTTP 503, as potentially **already sent** to the
provider. Before any automatic retry can occur, the controller records an
original, hash-linked `model_call_failed` event with
`model_http_request_sent="unknown"`, `provider_effect_uncertain=true`,
`completion_result_verified=false`, and `automatic_retry_suppressed=true`,
marks the active inference request failed, clears active model ownership,
and raises the original exception. The old request or any tool effect is
**not** silently replayed. It does not fabricate a successful model result
or claim the backend went offline. Historical model requests and all
original sessions remain unmodified.

The uncertainty guard also covers raw socket `OSError`, late response
`ValueError`/Unicode decoding failures and generic `ModelClientError` if
they reach the inference-send failure boundary. They cannot establish that
the original model request did not start. The dedicated, verified
pre-dispatch llama.cpp slot-refusal class remains a known **no-send**
exception; the ordinary `requests.ConnectTimeout` also remains a safe
preconnection retry. These conservative classifications do not assert that
every such error actually reached the model, only that a second send would
risk repeating an unverified effect.

One further recovery boundary is essential: the outer SWAAG action loop
intentionally catches `ValueError` when a **completed** model response
contains invalid structured JSON, so it can reconstruct a new, goal-matched
validation request. A `ValueError` originating inside the **unfinished
model inference transport** is not the same thing. After saving the exact
failure and no-replay record, the controller converts such errors to a
distinct `ModelInferenceEffectUncertainError` (with the original error as
its cause), so the outer semantic validation loop cannot accidentally
reinterpret an unfinished provider effect as an invitation to regenerate.

Malformed native server-sent events, a provider streaming error or a
finished stream lacking valid completion text now raise the more specific
`ModelStreamProtocolError` with `network_request_sent=true`. This class
preserves the important fact that inference **already reached** the server,
so the same controller source event and no-retry guard also applies. A
malformed stream cannot be interpreted as an unstarted call or retried as
a generic semantic validation failure.

A standard `requests.ConnectTimeout` is distinct: the connection was never
established, so the prior bounded retry remains available without claiming
that a prior model action completed. A previous, explicitly verified native
llama.cpp idle-slot admission refusal likewise reports *no model HTTP POST*
under its own source-backed branch; an actual absolute generation wall
exception and an unsupported provider-native function tool result already
have dedicated no-retry branches. This tightening is deliberate: a transient
failure may require a new, separately authorized original task rather than
risk replaying the old provider request.

Source tests exercise real `AgentRuntime.run_turn` with a fake model client
that raises a synthetic post-send `ReadTimeout`, `ConnectionError`, generic
transport `Timeout` or HTTP 503. Despite a retry budget greater than one,
the controller must make **one** model request, retain the exact original
failure and effect uncertainty, create no new tool call, and preserve the
hash-linked session after a fresh-runtime readback. A separate test proves
`ConnectTimeout` still follows the bounded verified preconnection retry
branch and completes successfully with a distinct second fake response.
Existing idempotent context resolution and tokenization retry tests remain
separately in scope. All tests are **model-free** synthetic transport
exceptions, not proof of how a particular live backend aborts a request;
real provider latency, true request-local progress and generalized agent
reliability must still be qualified under valid resource-broker admission.
