"""Independently verify internal retained receipt relationships at admission."""
from dataclasses import replace
import hashlib
import json

import pytest

from swaag.history_deletion_admission import (
    CompositeDeletionError, RetainedReceiptCommitment,
    stage_composite_deletion_candidate, require_composite_deletion_candidate,
)
from swaag.history_deletion_review import original_receipt_digest
from tests.test_history_deletion_mixed import (
    build, compile_mixed, rows, mutate, tree, ERASE_C, ERASE_OP, KEEP_C, KEEP_OP,
)


def commitments(records, key):
    return tuple(RetainedReceiptCommitment(row[key], original_receipt_digest(row))
                 for row in records)


@pytest.mark.parametrize("damage",[
    "control_payload","control_status","missing_processed_control",
    "completed_operation_link","linked_message","cross_retirement_link",
    "missing_retired_control","typed_retired_reference",
])
def test_mixed_stage_rejects_internally_inconsistent_reviewed_bundle(tmp_path,damage):
    original,review,_=build(tmp_path)
    events,fence,controls,ops=compile_mixed(original,review)
    controls=[dict(row) for row in controls]
    ops=[dict(row) for row in ops]
    target_control=next(row for row in controls if row["control_id"]==KEEP_C)
    target_op=next(row for row in ops if row["operation_id"]==KEEP_OP)
    if damage=="control_payload":
        target_control["message"]="different unrelated command"
    elif damage=="control_status":
        target_control.update(status="canceled",processed_at=None)
    elif damage=="missing_processed_control":
        controls.remove(target_control)
    elif damage=="completed_operation_link":
        target_op["operation_id"]="different_completed_operation"
    elif damage=="linked_message":
        target_op["message"]="different unrelated request"
        target_op["content_sha256"]=hashlib.sha256(target_op["message"].encode()).hexdigest()
    elif damage=="cross_retirement_link":
        retired=rows(original,"orchestrator_operations.sqlite3","operations","operation_id")[ERASE_OP]
        ops.append(retired)
        fence=replace(fence,operations=tuple(x for x in fence.operations
                                             if x.receipt.operation_id!=ERASE_OP))
    elif damage=="missing_retired_control":
        fence=replace(fence,controls=tuple(x for x in fence.controls if x.receipt.control_id!=ERASE_C))
    else:
        target_op["result_json"]=json.dumps({"source_operation_id":"uncertain_erase"})
    fence=replace(fence,retained_controls=commitments(controls,"control_id"),
                  retained_operations=commitments(ops,"operation_id"))
    before=tree(original)
    destination=tmp_path/"candidate"
    with pytest.raises(CompositeDeletionError):
        stage_composite_deletion_candidate(destination,events,fence,
                                           retained_controls=controls,retained_operations=ops)
    assert not destination.exists() and tree(original)==before


@pytest.mark.parametrize("damage",["control_payload","linked_message","typed_retired_reference"])
def test_mixed_admission_checks_relationships_even_with_matching_row_commitment(tmp_path,damage):
    original,review,_=build(tmp_path)
    events,fence,controls,ops=compile_mixed(original,review)
    destination=tmp_path/"candidate"
    stage_composite_deletion_candidate(destination,events,fence,
                                       retained_controls=controls,retained_operations=ops)
    if damage=="control_payload":
        mutate(destination,"history.sqlite3","UPDATE control_messages SET message=? WHERE control_id=?",
               ("different unrelated command",KEEP_C))
        controls=[r for r in rows(destination,"history.sqlite3","control_messages","control_id").values()
                  if r["payload_retired"]==0]
    elif damage=="linked_message":
        message="different unrelated request"
        mutate(destination,"orchestrator_operations.sqlite3",
               "UPDATE operations SET message=?,content_sha256=? WHERE operation_id=?",
               (message,hashlib.sha256(message.encode()).hexdigest(),KEEP_OP))
        ops=[r for r in rows(destination,"orchestrator_operations.sqlite3","operations","operation_id").values()
             if r["payload_retired"]==0]
    else:
        mutate(destination,"orchestrator_operations.sqlite3",
               "UPDATE operations SET result_json=? WHERE operation_id=?",
               (json.dumps({"source_control_id":"canceled_erase"}),KEEP_OP))
        ops=[r for r in rows(destination,"orchestrator_operations.sqlite3","operations","operation_id").values()
             if r["payload_retired"]==0]
    mistaken=replace(fence,retained_controls=commitments(controls,"control_id"),
                     retained_operations=commitments(ops,"operation_id"))
    before=tree(destination)
    with pytest.raises(CompositeDeletionError):
        require_composite_deletion_candidate(destination,mistaken)
    assert tree(destination)==before
