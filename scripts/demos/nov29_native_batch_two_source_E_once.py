#!/usr/bin/env python3
"""A NEW distinct one-use original: native two-call Qwen batch on context/orchestrator controls.

This is not a replay of rejected B or denied C/D originals. In its own
interpreter it reuses the reviewed, fixed-input batch C harness and replaces
only immutable original/task identities and selected read-only source paths.
Neither ordinary SWAAG CLI nor any prior provider task is touched.
"""
from __future__ import annotations

from scripts.demos import nov29_native_batch_two_source_C_once as base

FIRST='tests/test_context_compiler.py'
SECOND='tests/test_orchestrator_controls.py'
SESSION='owner-swaag-native-batch-E-distinct-original-20261129'
SCHEMA='swaag-native-two-file-provider-batch-original-E-v1'
OPT_IN='SWAAG_NATIVE_BROKER_DISTINCT_E_ONEUSE'
_E_READY=False


def configure_E():
    global _E_READY
    if _E_READY:return
    assert base.SCHEMA=='swaag-native-two-source-single-provider-response-new-original-C-v1'
    assert base.FILES==('tests/test_native_batch_source_agent.py','tests/test_native_tool_protocol.py')
    old=set(base.FILES)
    base.SCHEMA=SCHEMA
    base.SESSION=SESSION
    base.FIRST=FIRST
    base.SECOND=SECOND
    base.FILES=(FIRST,SECOND)
    base.SOURCES=tuple(x for x in base.SOURCES if x not in old)+(
        'scripts/demos/nov29_native_batch_two_source_E_once.py',
        'scripts/demos/verify_nov29_native_batch_two_source_E_once.py',
        'tests/test_nov29_native_batch_two_source_E_once.py',
        FIRST,SECOND,
    )
    base.OPT_IN=OPT_IN
    _E_READY=True


def main():
    configure_E()
    return base.main()


if __name__=='__main__':
    raise SystemExit(main())
