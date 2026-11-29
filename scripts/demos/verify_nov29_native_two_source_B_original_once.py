#!/usr/bin/env python3
"""Independent read-only original Git and provider-source oracle for B task.

This new verifier does not send model requests, execute tools, change original
journals or infer missing results from the previous denied two-source task.
"""
from __future__ import annotations

from scripts.demos.nov29_native_two_source_B_original_once import configure_original_B
from scripts.demos import nov29_broker_native_two_source_oneuse as original
from scripts.demos import verify_nov29_broker_native_two_source_oneuse as checker


def configure_verifier_B() -> None:
    configure_original_B()
    for name in ('SCHEMA','SESSION','MODEL','FIRST','SECOND','SOURCES','TWO_SOURCES'):
        setattr(checker,name,getattr(original,name))


def check(*args,**kwargs):
    configure_verifier_B()
    return checker.check(*args,**kwargs)


def main() -> int:
    configure_verifier_B()
    return checker.main()


if __name__=='__main__':
    raise SystemExit(main())
