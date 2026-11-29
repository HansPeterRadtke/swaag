#!/usr/bin/env python3
"""Distinct source-pinned real SWAAG AST-tool fidelity holdout; never replay old run.

Unlike the independent November 29 manual source-reading run, this version
requires the registered non-executing AST inspector to supply exact counts
before calculator. It is a NEW original task, with its own one-use marker.
"""
from __future__ import annotations

from scripts.demos import nov28_ast_reliability_oneuse as base

SOURCES = (
    'tests/test_native_tool_messages.py',
    'tests/test_model_inference_transport_uncertainty.py',
)
MISSING = 'tests/test_native_ast_inference_obsolete_20261129.py'
OPTIN = 'SWAAG_NOV29_NATIVE_AST_FIDELITY_NEW_ONCE'
SCHEMA_ID = 'swaag-nov29-native-ast-fidelity-oneuse-v1'
SESSION_NAME = 'native-ast-fidelity-unique-nov29'


def configure():
    base.SOURCES = SOURCES
    base.MISSING = MISSING
    base.OPTIN = OPTIN
    base.SCHEMA_ID = SCHEMA_ID
    base.SESSION_NAME = SESSION_NAME


def main():
    configure()
    return base.main()


if __name__ == '__main__':
    raise SystemExit(main())
