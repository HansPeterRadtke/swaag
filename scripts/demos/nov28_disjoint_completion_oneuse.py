#!/usr/bin/env python3
"""One distinct source-backed core agent experiment using disjoint completion JSON.

The one-use harness, immutable evidence protocol, broker checks and source
oracle are reused from the independently tested AST agent demo. Frozen source
files, missing-path failure, objective, model seed, config and session name are
NEW. The old runs are never invoked or replayed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from typing import Iterator

from scripts.demos import nov28_ast_reliability_oneuse as base
from scripts.demos import verify_nov28_ast_reliability_oneuse as oracle
from swaag.config import load_config

SOURCES = (
    "tests/test_model_context_limit.py",
    "tests/test_tokens.py",
)
MISSING = "tests/test_retired_token_budget_before_chat_roles_20261121.py"
SCHEMA_ID = "swaag-core-disjoint-completion-oneuse-v1"
OPTIN = "SWAAG_NOV28_DISJOINT_COMPLETION_ONCE"
SESSION_NAME = "disjoint-completion-token-budget-source-once"


def _new_task() -> str:
    return f'''Evaluate core SWAAG's present model context and token-budget source tests.
This is a NEW read-only, source-backed verification distinct from earlier tasks.
You may use ONLY python_source_structure and calculator. Never execute the
inspected source code, issue shell commands, write files, use browsers or
change any provider, account or system service.

First deliberately call python_source_structure exactly once for:
{MISSING}
That old file is missing. Observe the actual tool error. Do NOT retry it.
Recover by invoking the real python_source_structure tool SEPARATELY for:
{SOURCES[0]}
{SOURCES[1]}
Use the observed top_level_test_functions count from each exact tool receipt,
not mental counting of snippets or guessed numbers. Report the FIRST exact
top-level test function name and full source path from EACH tool result.
Call the calculator tool on the two observed test counts and report the actual
expression and numeric result. Complete only when all real evidence agrees:
the controlled missing-file failure, two correct source hashes/counts/names,
the genuine calculator receipt and a supported final answer. If verification
is incomplete, report it explicitly without claiming success.
'''


def _config_addition(original: str) -> str:
    needle = "completion_evaluation_enabled = true\n"
    if original.count(needle) != 1:
        raise ValueError("Expected one versioned completion setting in base runner")
    return original.replace(needle, needle + "completion_structured_decision_schema = true\n")


@contextmanager
def scenario() -> Iterator[None]:
    """Change only local in-process benchmark constants; restore every one."""
    original = {
        "SOURCES": base.SOURCES,
        "MISSING": base.MISSING,
        "SCHEMA_ID": base.SCHEMA_ID,
        "OPTIN": base.OPTIN,
        "SESSION_NAME": base.SESSION_NAME,
        "prompt_text": base.prompt_text,
        "config_text": base.config_text,
        "preflight": base.preflight,
    }
    try:
        base.SOURCES = SOURCES
        base.MISSING = MISSING
        base.SCHEMA_ID = SCHEMA_ID
        base.OPTIN = OPTIN
        base.SESSION_NAME = SESSION_NAME
        base.prompt_text = _new_task
        base.config_text = lambda repo, folder: _config_addition(original["config_text"](repo, folder))

        def guarded_preflight(repo: Path, folder: Path) -> dict:
            manifest = original["preflight"](repo, folder)
            config = load_config([str(folder / "config.toml")])
            if config.runtime.completion_structured_decision_schema is not True:
                raise ValueError("New benchmark requires disjoint completion verdict wire format")
            if config.tools.enabled != ["python_source_structure", "calculator"]:
                raise ValueError("Benchmark source tool policy changed")
            return manifest

        base.preflight = guarded_preflight
        yield
    finally:
        for name, value in original.items():
            setattr(base, name, value)


def verify(repo: Path, folder: Path) -> dict:
    result = oracle.verify(repo, folder, sources=SOURCES, missing=MISSING, schema_id=SCHEMA_ID)
    journal = list((folder / "sessions").glob("session_*/complete_history.jsonl"))
    if len(journal) != 1:
        raise ValueError("Expected exactly one original holdout session journal")
    reviewers = []
    normalized = []
    for line in journal[0].read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["type"] == "model_response_received" and row.get("payload", {}).get("kind") == "completion_evaluation":
            try:
                body = json.loads(row["payload"]["completion"]["text"])
            except (ValueError, TypeError, KeyError):
                body = None
            reviewers.append({"sequence": row["sequence"],
                              "proper_nested_decision": isinstance(body, dict)
                              and isinstance(body.get("decision"), dict)
                              and isinstance(body["decision"].get("complete"), bool)
                              and not (body["decision"]["complete"] and
                                       "remaining_work" in body["decision"]),
                              "complete": body.get("decision", {}).get("complete")
                              if isinstance(body, dict) else None})
        if row["type"] == "completion_evaluated":
            normalized.append(row["payload"])
    reviewer_schema_valid = bool(reviewers and all(x["proper_nested_decision"] for x in reviewers))
    no_bad_accepted = bool(normalized and all(x.get("completion_wire_contract") == "disjoint_decision_branch_v1"
                                           and x.get("completion_claim_inconsistent") is False
                                           for x in normalized))
    result["checks"]["all_model_completion_responses_used_nested_branch_schema"] = reviewer_schema_valid
    result["checks"]["all_completion_runtime_verdicts_were_disjoint_and_consistent"] = no_bad_accepted
    result["passed"] = sum(result["checks"].values())
    result["total"] = len(result["checks"])
    result["status"] = "verified_first_pass" if all(result["checks"].values()) else "failed_or_unverified"
    result["reviewer_metadata"] = reviewers
    result["task_is_distinct_from_prior_source_pair"] = True
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--lease-id", default="")
    parser.add_argument("--max-wall-seconds", type=int, default=900)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if sum((args.prepare, args.run, args.verify)) != 1:
        parser.error("Choose exactly one of --prepare, --run or --verify")
    if args.verify:
        if args.out is None or args.out.exists():
            parser.error("A fresh, nonexistent --out path is required")
        verdict = verify(args.repo, args.evidence)
        args.out.write_text(json.dumps(verdict, indent=2) + "\n")
        print("INDEPENDENT_DISJOINT_COMPLETION_VERDICT", json.dumps({
            "status": verdict["status"], "passed": verdict["passed"],
            "total": verdict["total"], "model_requests": verdict["real_model_request_count"],
        }))
        return 0 if verdict["status"] == "verified_first_pass" else 3
    with scenario():
        if args.prepare:
            manifest = base.prepare(args.repo, args.evidence)
            print("PREPARED_NEW_DISJOINT_COMPLETION_ONEUSE_NO_MODEL", json.dumps({
                "schema": manifest["schema"], "source_revision": manifest["source_revision"],
                "source_counts": [x["test_declarations"] for x in manifest["sources"].values()],
                "tool_names": manifest["tool_names"],
            }))
            return 0
        if not 90 <= args.max_wall_seconds <= 1800:
            parser.error("Max wall duration must be between 90 and 1800 seconds")
        return base.run(args.repo, args.evidence, args.lease_id, args.max_wall_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
