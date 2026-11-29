# Verified real Qwen native two-function source task, 29 November 2026

**Observed result:** One genuine original Qwen Coder model task completed two
different registered, read-only Python source inspections in **one** original
native `assistant.tool_calls` response, then a separate original model
request produced a correct source-grounded JSON answer. The owner-only
independent Git/original native provider/tool/event/role source verifier
passed **14 of 14 checks**. This is a single accepted original, **not** a
statistically supported general native-tool reliability percentage and not
a claim of cross-worker or long-running autonomous agent success.

## Fixed original input, model and permitted computer task

The original task is source-revision-bound to
`7835df884d8c6078252aa0b1e8fee1cd04725754` (the original, clean SWAAG
canonical main at the time of generation). The separately owner-authorized
one-use task/independent read-only verifier live in
`scripts/demos/nov29_native_batch_two_source_E_once.py` and
`scripts/demos/verify_nov29_native_batch_two_source_E_once.py`.

The user requested two original registered `python_source_structure` calls,
**in one native model response**, using two distinct provider-issued call IDs
and in this precise order:

* `tests/test_context_compiler.py` — original Git AST contains 13 top-level
  test functions, with first `test_context_compiler_accounts_named_components_and_output_reserve`.
* `tests/test_orchestrator_controls.py` — original Git AST contains 11
  top-level test functions, with first
  `test_ordinary_correction_invalidates_inflight_planner_action`.

The task asked the model to inspect both source files through the actually
registered non-executing AST reader and provide exactly
`{"first":{"count":13,"first_test":"..."},"second":{"count":11,"first_test":"..."},"combined_count":24}`
with each first test function name taken from its respective original tool
result. The original user request did **not** supply those answers. The
source reader was enabled as an explicitly permissioned, stateful **read-only**
tool, with scoped source roots, a two-megabyte source limit, and all
side-effect tools disabled. The model did not execute Python source or
receive shell, browser, publishing, account or arbitrary worker tools.

The resident model was
`qwen3-coder-30b-a3b-instruct-q4-k-m`. Both actual generation calls used
the explicitly configured local llama.cpp native function interface,
model-free exact chat-template/token preflight and a checked owner
resource-broker/exchange lease. The configured source request had one
advertised required AST function; the final request advertised no further
functions. The model's original native ID strings, original transcript,
private endpoint and broker credentials are retained **only in private
owner evidence**, not in this public-safe summary.

## Actual original execution and measured outcome

| Exact observed fact | Source-backed result |
| --- | ---: |
| Real model generation requests | 2 |
| Original model-generated native function calls | 2 (distinct IDs) |
| Actual SWAAG registered AST tool executions | 2 |
| Original permissioned file-read requests and read results | 2 each |
| Initial model message roles | `system, user` |
| Final model message roles | `system, user, assistant, tool, tool` |
| Exact backend model-free input tokens | 696 first; 1,447 final |
| Provider-reported completion tokens | 155 first; 50 final |
| Initial model-request-to-response event interval | 3.502 seconds |
| Final model-request-to-response event interval | 2.965 seconds |
| Registered source-tool call-to-result intervals | 0.030; 0.032 seconds |
| Original task wall-clock elapsed | **18.085 seconds** |
| Expected and confirmed combined test count | **24** |
| Original independent acceptance | **14 of 14 passed** |

The request-to-response event intervals are measured from the original
append-only session event timestamps; they are not a complete end-to-end
inference-service profile. The difference between the complete 18.085-second
task and these model/tool intervals includes resource checks, exact
backend metadata/template/token preflights, session history, controller work
and other scheduling/transport overhead. Those components were not
separately instrumented in this original and must **not** be individually
assigned an invented latency. No performance statistic is extrapolated from
one task.

## Independent acceptance, stored source and reproducibility boundaries

The original source is a clean Git revision and fixed-source manifest with
two independently parsed AST declarations. The private owner evidence
includes the complete original session events, original model streams,
provider-generated function IDs, actual filesystem read text, source hashes,
executed tool receipts, strictly mapped final JSON, measured event timings,
model configuration, one-use marker and the independent read-only verdict.
The verifier reconstructs the original hash chain, both actual provider-native
calls and exact arguments, original native message roles and token budgets,
actual source file-read event text against the pinned Git blobs, correct
strict JSON answer, and no extra model/tool effects or retries. Its final
verdict is `verified_first_pass`, with fourteen positive checks and no failed
checks. The original result file records `real_model_complete_pending_independent_verification`
because the independent verdict is a separate later action; the independent
verifier actually **did** complete and accept it.

The local source tests can be reproduced without real model calls by running
`python -m pytest -q tests/test_nov29_native_batch_two_source_E_once.py`
and the native batch controller tests on a qualified installed SWAAG source.
The actual original inference is **one-use** and must not be replayed, even
for a demonstration. A separate future real test requires a distinct new
original, independent source manifest and owner approval, fresh broker lease,
registered shared-model consumer and observed idle inference slot before
each provider request. Do not repeat the original provider/model/tool effect,
change its frozen source, or relabel earlier denied trials as successful.

## Controlled failure evidence and remaining limitations

A different, earlier real Qwen source task emitted **two valid and correctly
ordered** native function calls in one model response, but the then-current
strict single-function controller refused the response before any tool was
executed. That response was a verified controller limitation, was retained,
and was **not** replayed. This separate failure motivated the new bounded
batch controller. Local regression also verifies controlled cancellation
between completed source reads and the as-yet unsent final provider request,
source/error detection, changed permissions, failed tool preflight and
no-replay of uncertain final requests. These are genuine local controller
observations; they are **not** real Qwen controlled-recovery acceptance.

The successful real E original demonstrates the corrected two-source batch
path for one permissioned source task. It does **not** demonstrate arbitrary
multi-tool workflows, agent-to-agent delegation, shell/browser changes,
interactive recovery after a sent-but-uncertain effect, longer task
reliability, service reservation priority or production rollout. The owner
resource broker remained a logical reservation and another project's Qwen
consumer was preserved. No website, external account, marketplace, trading,
voice or Android system was changed to create this evidence.

The public-safe numbers and limitation statements can be handed to the ONE
shared owner website/sales worker for accurate communication, but publication
on the website or an external buyer channel requires separate authorization.
Private owner source records and original provider data must remain outside
public Git history.
