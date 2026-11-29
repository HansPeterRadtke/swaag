#!/usr/bin/env python3
"""Second, genuinely distinct owner-native source task, not denied original replay.

Two DIFFERENT user-selected Python source files, new exact original Git blob
manifest, new task/session schema, private one-use marker and preserved source
oracle. This isolated experiment is not activated by ordinary SWAAG CLI.
"""
from __future__ import annotations

from scripts.demos import nov29_broker_native_two_source_oneuse as original

NEW_FIRST='tests/test_native_multi_source_agent.py'
NEW_SECOND='tests/test_native_tool_messages.py'
_B='swaag-native-two-source-independent-second-original-B-20261129'
_CONFIGURED=False


def configure_original_B() -> None:
    """Fixed task identity, no user-selected arbitrary paths or prior rerun."""
    global _CONFIGURED
    if _CONFIGURED:return
    assert original.FIRST=='tests/test_native_broker_agent.py'
    assert original.SECOND=='tests/test_nov29_broker_native_cancel_resume_oneuse.py'
    old=original.TWO_SOURCES
    original.SCHEMA='swaag-native-two-source-distinct-independent-second-original-B-v1'
    original.SESSION=_B
    original.FIRST=NEW_FIRST
    original.SECOND=NEW_SECOND
    original.TWO_SOURCES=(NEW_FIRST,NEW_SECOND)
    original.SOURCES=tuple(x for x in original.SOURCES if x not in old)+(
        'scripts/demos/nov29_native_two_source_B_original_once.py',
        'scripts/demos/verify_nov29_native_two_source_B_original_once.py',
        NEW_FIRST,NEW_SECOND,
    )
    original.OPTIN='SWAAG_BROKER_NATIVE_TWO_SOURCE_DISTINCT_B_ONEUSE'
    _CONFIGURED=True


def main() -> int:
    configure_original_B()
    return original.main()


if __name__=='__main__':
    raise SystemExit(main())
