# SWAAG installed runtime acceptance correction — 29 November 2026

SWAAG's **source** regression and a wheel installed into an isolated new
prefix are not by themselves proof that the existing shared SWAAG service
interpreter is current. The owner integrity supervisor independently identified
an earlier maintenance preflight that had supplied `--installed` pointing at
`src/swaag` itself. That comparison naturally returned identical bytes but
never tested the actual `site-packages/swaag` tree. It was **incorrect** to
report that historical result as deployed package acceptance.

Actual first-party default preflight without a false installed override,
using `scripts/verify-installed-package.py` with the canonical repository and
normal shared virtual environment, independently reproduced the following
current disk results:

* Jetson shared Python 3.13 environment: **FAIL**. Git source has 226 package
  files, actual installed site-packages has 195, with 31 missing in the
  installed tree and 35 differing; SQLite 3.53.1 supports the required 3.51.3
  minimum. The installed package's on-disk modification date indicates an
  older October release.
* Nitro shared Python 3.12 environment: **FAIL**. Git source has 226 files,
  actual installed site-packages has 222, with four missing and seven differing.
  SQLite 3.45.1 is below the minimum 3.51.3. A source-file-only copy would not
  correct this interpreter mismatch.

The correct verifier uses the **target interpreter in isolated Python mode**
for package root detection and checks SQLite's in-memory FTS5 capability,
followed by distinct source and installed disk-file SHA comparisons. Its
report never proves active daemon bytes have been reloaded. The code now
rejects an explicit `--installed` root that resolves to the source package
itself, or its parent/child directory; the regression reproduces the
historical false acceptance before the fix and expects fail-closed afterward.
The report also carries a separate `installed_runtime_preflight_passed`
indicator. **Only** the real `--venv` mode, with source bytes and SQLite
both qualified, can set that indicator to true. A deliberately copied
`--installed` override may still have `passed=true` as an offline *file*
comparison, but always has `installed_runtime_preflight_passed=false`, a
null runtime probe and a distinct `offline_disk_comparison_only` marker.
An arbitrary override remains an offline comparison, **not** a release gate.

Release requirements are separate: build and install the canonical source
into a new isolated **non-editable** package prefix using the qualified
interpreter and offline pinned dependencies; run the real verifier with
`--venv` targeting that new installation, not `--installed` pointing at a
source directory; verify actual imported module origin, actual console CLI
and a local no-model operation. Preserve source and private original journals.
Inspect actual shared environment consumers, service ownership and safe
release authority before replacing or altering the established shared SWAAG
virtual environment. Do not stop a shared model, overwrite another agent's
files, or equate a passing isolated installation with a completed shared
installation deployment. Qualification may be reported independently even
when live shared deployment is deliberately left unchanged.

## Correct isolated non-editable installation, observed acceptance

The owner-directed continuation produced an actual **non-editable SWAAG
wheel** from current canonical main and installed it into an independent
private Python virtual environment on each tested machine. For both
isolated environments, the first-party verifier used the normal `--venv`
path and resolved the installed `swaag` from the **target interpreter's
`site-packages`**, not the checkout. Files were compared by full SHA-256.
Both had the expected **226** current package files with zero missing, extra
or different content. The installed module origin was independently read
from an isolated Python process with no inherited `PYTHONPATH`. The installed
console entry point then ran `--help`, a private empty `sessions --json`
command, and a bounded tool catalog with read-only tools. All generated
session databases and logs belonged to the task's private evidence root;
**no model POST, shared service or live user history** was touched.

**Jetson isolated result:** Python 3.13.14, SQLite 3.53.1 with FTS5,
OpenTelemetry import present, and 226 of 226 actual installed SWAAG source
files matching canonical source. Its 27 installed distributions satisfied
`uv pip check` and their versions matched the present `uv.lock`. The
**complete offline lock synchronization initially failed** because the
matching cryptography wheel was not cached; that failure was preserved.
The SWAAG package itself was then built as a real offline wheel and installed
with no dependency download, while the necessary already-installed
runtime dependency files were copied into the **private isolated prefix**.
Approximately 26 MB of these files was separately SHA-verified against the
existing shared dependency snapshot. This is verified byte provenance, not a
claim that the failed `uv sync` command actually succeeded.

**Nitro isolated result:** Python 3.12.3, private SQLite 3.53.4 with FTS5 and
matching ICU 78 libraries, a fresh offline non-editable SWAAG wheel and
**226 of 226** actual installed SWAAG source files matching. Its 24 base
runtime distribution versions matched the current `uv.lock`, and
`uv pip check`, isolated imports, CLI help, private empty sessions and
scoped non-model tools passed. Dependencies were taken from a separately
qualified, preserved prior **private** Nitro dependency installation and
verified byte-for-byte. A private launcher explicitly supplies the private
SQLite/ICU library path; without that launcher, the isolated Python 3.12
interpreter still loads the system SQLite 3.45.1, which the proper verifier
correctly rejects. This is an explicitly qualified **launcher-dependent**
isolated runtime, **not** a fix to Nitro's shared virtual environment.

## Shared deployment boundary is not cleared

After isolated qualification, reusing the first-party normal preflight against
the **existing shared** environments still fails exactly as observed above.
The existing Jetson shared site-packages remains the October installation;
Nitro's shared site-packages and default SQLite also remain unchanged.
Read-only process and system-service inspection did not find an active SWAAG
worker using those packages during the check, but registered SWAAG
communication/wakeup and related service definitions can be started later.
An absence of current open file handles is **not** proof that all scheduled,
manual or external consumers have been released. This SWAAG turn has no
separately verified exclusive maintenance/restart window for those shared
services and no authority to alter the other project's voice gateway.
Therefore **no shared virtual environment was overwritten, replaced or
restarted**. The isolated qualified runtimes are source/runtime acceptance
evidence only, not a claim of a deployed service upgrade.

The necessary later shared-release verification is concrete: identify the
actual service owner and every active/latent consumer, establish an authorized
quiet release window or atomic versioned runtime switch with rollback,
verify the correct Python and SQLite **from the service process itself**,
then re-run the real default source-to-installed check and a non-destructive
installed CLI/service health check. If either consumer/authority check fails,
leave the shared runtime unchanged. Private evidence includes wheel and
installed package SHA, dependency hashes, read-only compatibility reports,
CLI outputs and the actual preflight failure and success reports. No model
replay or irreversible provider action is part of this acceptance procedure.

## Additional installed-runtime persistence check and consumer inventory

The isolated-installed package was also exercised **without any model** by
constructing a new `AgentRuntime` from the installed site-packages against
explicit private session, workspace and logging roots. It wrote its own
`session_created` and `environment_initialized` events; the original event
history had zero `model_request_sent`, `tool_called` or `tool_result` events.
A separate invocation of the **installed** `swaag sessions --json` command
then reopened and identified exactly that private session on **both Jetson
and Nitro**. This proves basic installed CLI/history persistence under those
qualified prefixes, not full native-model or active-service acceptance.

The shared-unit inspection found, on Jetson and Nitro, service definitions
for `swaag-communication.service` and `thor-swaag-communication.service`
whose `ExecStart` points directly at the **shared**, currently stale SWAAG
virtual environment. Both were inactive at the sampled moment, but an
inactive registered service can later start. Jetson's separate
`swaag-otel-collector.service` was active with its own collector executable;
that service was not stopped or changed. No process using the shared SWAAG
Python executable appeared in the sampled process list; no package file
handles were found in the sampled read-only check. Neither an empty process
list nor a missing project-exchange consumer claim establishes a future
exclusive release window. Accordingly **the shared Jetson and Nitro venvs
were deliberately not modified**. Site-package bytes and qualified SQLite
for the isolated candidate, not a shared-service switch, are the achieved
acceptance level.

The failed first Nitro candidate, which had a compatible but off-lock
snapshot of current shared dependencies, was replaced by a private candidate
with the lock-matching base runtime dependencies and a verified private
SQLite/ICU bundle. After confirming the retained candidate passed its real
installed-package and no-model checks, comparing the 226 SWAAG installed
source files byte-for-byte with the now-redundant first candidate, and
confirming zero open file consumers, **only the disposable old candidate
prefix was deleted**, reclaiming about 71 MB. The protected original source,
private logs, shared runtime, retained correct candidate and independent
qualification evidence were untouched. The exact file-level SHA records and
before/after available-byte measurements are preserved privately.
