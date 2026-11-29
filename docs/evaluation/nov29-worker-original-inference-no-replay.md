# Durable SWAAG worker: do not resume an unverified original model effect

A worker failure is not evidence that its last provider inference was never
received. The first-party runtime records `model_request_sent` just before
attempting the model transport. When a remote stream then fails or a worker
process disappears, the model may have performed its inference even if the
caller never received an answer. A normal `WorkerManager.resume()` previously
accepted a worker in the `failed` state, which could resubmit the original
model task without reconciling that sent-but-unverified request. The failure
was **reproduced using a deterministic local provider substitute**: the
runtime persisted a request and `provider_effect_uncertain=True` failure,
then the worker manager allowed a new `resume()` instead of refusing. This
is a controller defect; it was not detected by earlier source-only tests.

The corrected controller reads the worker's **durable original event history**
before any worker resume, control-message-triggered restart or supervisor-style
queued re-entry. It correlates each `model_request_sent` with the exact
`model_response_received` or an explicit and independently recorded
`model_http_request_sent=False` pre-send refusal for that same `call_id`.
An unresolved request, an explicit sent or unknown transport status, or a
failure with `provider_effect_uncertain=True` or
`automatic_retry_suppressed=True` **blocks another worker model request**.
The original worker remains failed and its evidence is retained. This check
also happens before enqueuing a new control message, so a failed worker cannot
be restarted indirectly just by supplying a new instruction. If a separate
supervisor changes the stored state directly to queued, the execution
boundary still fails closed and records the refused restart in the worker
ledger. A confirmed model slot refusal *before sending* remains resumable
and is not incorrectly classified as an uncertain provider effect.

A failed worker's original model request is not authority to retry itself;
reconciliation requires separately verified provider-side evidence or a
new, independently scoped original task. The controller deliberately does
not fabricate that receipt. Uncertain already-sent provider effects remain
non-replayable. These are scoped worker-model safety protections, not a
change to voice/Android or shared model services.

Regression source:
`tests/test_worker_uncertain_model_resume.py`. It covers an uncertain real
model-client error injected locally, durable failed-worker resume, a new
control message, an orphan with a recorded sent-but-unpaired model request,
a proven pre-send-only refusal, a queued restart that bypasses the public
resume API and worker durable event readback. The test intentionally uses
no live Qwen request, no provider credentials and no external effects.
Existing worker completion, cancellation, redirection, delegated-tool and
source/history regressions must also pass before publication. Exact old
histories are preserved, not rewritten to manufacture a safe state.

This source correction does **not** claim that any stale shared SWAAG
installation was upgraded. Until the correct host/service release gate is
separately verified, the source change remains source-published only.
