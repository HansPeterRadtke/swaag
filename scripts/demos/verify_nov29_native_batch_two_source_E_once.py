#!/usr/bin/env python3
"""Independent no-network read-only original-Git/source verifier for E.

Does not execute any tool or replay any historical provider effect.
"""
from __future__ import annotations

from scripts.demos.nov29_native_batch_two_source_E_once import configure_E
from scripts.demos import nov29_native_batch_two_source_C_once as base
from scripts.demos import verify_nov29_native_batch_two_source_C_once as oracle


def configure_verifier_E():
    configure_E()
    for key in ('SCHEMA','SESSION','MODEL','FIRST','SECOND','FILES','SOURCES'):
        setattr(oracle,key,getattr(base,key))


def check(*args,**kwargs):
    configure_verifier_E()
    return oracle.check(*args,**kwargs)


def main():
    configure_verifier_E()
    return oracle.main()


if __name__=='__main__':
    raise SystemExit(main())
