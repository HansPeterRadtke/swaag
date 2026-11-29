#!/usr/bin/env python3
"""Independent immutable-source and model/tool event oracle for Nov 29 real run."""
from __future__ import annotations

from scripts.demos import verify_nov28_core_agent_oneuse as verifier
from scripts.demos.nov29_native_reliability_oneuse import SOURCES, MISSING


def main() -> int:
    # Verification reopens the actual immutable original Git source revision.
    # It does not use the previous agent's claimed counts or final answer.
    verifier.SOURCES = SOURCES
    verifier.MISSING = MISSING
    return verifier.main()


if __name__ == "__main__":
    raise SystemExit(main())
