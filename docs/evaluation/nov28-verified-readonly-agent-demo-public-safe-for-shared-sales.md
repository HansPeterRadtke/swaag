# SWAAG core agent: verified read-only multi-step source audit

**Source-backed demonstration.** On November 28, 2026, SWAAG ran an actual, independently verified, one-use multi-step computer task on the resident local Qwen3 Coder 30B A3B instruction model. The task used only permission-checked read-only Python source inspection and a calculator; the model could not execute inspected source, write user files, access accounts, issue shell commands or change external systems.

The fixed original task asked SWAAG to inspect two independent parts of its own checked-in Python test suite after deliberately encountering an obsolete file path. The model first called the source tool on the missing file and received a genuine filesystem error, then recovered by selecting the exact permitted structural source tool on the two existing files. It obtained the independently checked top-level test declaration counts of **twenty-eight** and **fourteen** and invoked the calculator with those actual operands, obtaining **forty-two**. It provided both file paths and source-backed function names in its final answer.

The model's completion reviewer used a newly tested structured schema that separates the successful `complete` decision from the incomplete `remaining_work` fields, preventing a known contradictory JSON verdict. It returned a valid completed decision on its first review. The complete task involved **six actual model request/response pairs**, **four real tool calls**, **one controlled tool failure with autonomous recovery** and an elapsed time of **212.167 seconds**. The six model response durations were 22.405, 16.018, 43.563, 27.291, 46.361 and 23.946 seconds. The fixed source revision was `b27b3a1084ee8cf2f3245b6e1b4c21429dd2c4b2`.

An independently implemented, read-only verifier examined the complete original append-only, hash-linked session history; frozen source blobs and hashes; all actual model requests and results; native message roles; original tool request/result pairing; observed filesystem error, subsequent recovery and AST source counts; real calculator operands and output; and the final answer and completion verdict. **All sixteen independent checks passed.** A separate new process replayed the saved session without reissuing any model or tool action, and the original history hash remained unchanged. The evidence stays privately retained under the owning project's original verified receipt.

**Limits:** This demonstrates one genuine completed read-only software source-audit task, not the autonomous reliability of all tasks or all models. Two different earlier source-audit experiments failed independent completion criteria; their original failures are preserved and not relabeled as successes. The local model's native chat-message roles are verified, but true provider-generated tool IDs and full native tool response correlation are **not** established by this task. It does not validate phone/voice interfaces, live trading, product sales, production websites, or irreversible external actions. The different task and model inputs do not support a causal speedup claim over the failed earlier runs.

**Evidence entrypoints:** Canonical SWAAG source `scripts/demos/nov28_disjoint_completion_oneuse.py` and its separate source-backed verifier, plus `docs/evaluation/nov28-holdout-python-ast-agent-once.md`, show the reproducible task and verification method without exposing the owner-private original journal or network address. Publishing a marketing claim or website revision is a separate project/owner-authorized action; this artifact itself makes no external commercial claim beyond the cited observed run.

**Subsequent distinct-task reliability sampling, also independently verified:**
Two later one-use source-audit repetitions used different frozen source pairs and
model seeds. Neither produced a first model action: both independently retained
original logs show a request read timeout after roughly 168 seconds and zero
successful tool execution. In one of these, the originally permitted initial
output allowance was large; in the other, a separately configured 2,048-token
first-action output maximum was actually sent to the server, without changing
original source input. The smaller output limit therefore **did not eliminate
response timeouts**. The original two failed trials remain failed, and none
was replayed or silently restarted. These are *different tasks* potentially
under different shared model demand, not a controlled paired trial proving
which condition caused the timeouts. A source-only verified safeguard has value,
but buyer-facing material must not claim broad autonomous reliability or
low-latency service from one first-pass success. An independently verified,
reproducible first-pass source task can be shown as one completed example only.

This report is a **public-safe technical evidence handoff to the one enrolled
shared sales/website worker for editorial evaluation**, not a website
publication, customer statement, accepted listing, sale, outreach or license.
Only that worker may evaluate publishing it with the appropriate separate
authorization and review. Exact original session histories and private host
addresses remain protected outside this repository.
