#!/usr/bin/env python3
"""Independent immutable Git source, AST counts and genuine model/tool oracle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.demos.verify_nov28_ast_reliability_oneuse import verify
from scripts.demos.nov29_native_ast_fidelity_oneuse import SOURCES, MISSING, SCHEMA_ID


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():
        raise ValueError('Never replace a prior independent verdict')
    result=verify(args.repo,args.evidence,sources=SOURCES,missing=MISSING,schema_id=SCHEMA_ID)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print('INDEPENDENT_NATIVE_AST_FIDELITY',json.dumps({
        'status':result['status'],'passed':result['passed'],'total':result['total'],
        'model_requests':result['real_model_request_count'],
        'tool_names':result['actual_tool_calls'],
    }))
    return 0 if result['status']=='verified_first_pass' else 3


if __name__=='__main__':
    raise SystemExit(main())
