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
