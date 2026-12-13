"""Read-only, exact review of one original semantic index.

A vector is a rebuildable derivative, not canonical content. The old schema
does not establish model/version provenance or embedding fidelity; no model
call is made here. Every original row and cursor requires explicit review,
and each row's text digest must match an exact original agent-status field.
All original vector payloads are omitted from the staged replacement.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from typing import Sequence

from swaag.history_deletion_admission import (
    CompositeDeletionError, _MAX_DB_BYTES, _checked_snapshot, _file_stamp,
    _exact_database_digest,
    _strict_receipt_json,
)
from swaag.history_deletion_candidate import _MAX_EVENTS
from swaag.types import HistoryEvent
from swaag.utils import stable_json_dumps

_HASH = re.compile(r"[0-9a-f]{64}")
_MAX_ROWS = _MAX_EVENTS * 8
_MAX_VECTOR_BYTES = 2 * 1024 * 1024
_MAX_DIMENSIONS = 65536
_MAX_COPY_JSON_CHARS = 16 * 1024 * 1024
_MAX_COPY_JSON_DECODINGS = 8


@dataclass(frozen=True, slots=True)
class EmbeddingRowDisposition:
    sequence: int
    field: str
    expected_row_sha256: str

    def __post_init__(self):
        if (type(self.sequence) is not int or not 1<=self.sequence<=_MAX_EVENTS
                or not isinstance(self.field,str) or not 1<=len(self.field)<=128
                or not isinstance(self.expected_row_sha256,str)
                or _HASH.fullmatch(self.expected_row_sha256) is None):
            raise ValueError("invalid original embedding row disposition")


@dataclass(frozen=True, slots=True)
class EmbeddingSourceReview:
    """Transient exact file, row and cursor commitments; no retained digests."""
    expected_file_sha256: str
    rows: tuple[EmbeddingRowDisposition,...]
    complete_through: int | None

    def __post_init__(self):
        if (not isinstance(self.expected_file_sha256,str)
                or _HASH.fullmatch(self.expected_file_sha256) is None
                or type(self.rows) is not tuple or len(self.rows)>_MAX_ROWS
                or any(not isinstance(row,EmbeddingRowDisposition) for row in self.rows)
                or len({(r.sequence,r.field) for r in self.rows})!=len(self.rows)
                or (self.complete_through is not None and (
                    type(self.complete_through) is not int
                    or not 0<=self.complete_through<=_MAX_EVENTS))):
            raise ValueError("invalid original embedding store review")


@dataclass(frozen=True, slots=True)
class _ReviewedEmbeddingLineage:
    hashes: frozenset[str] = frozenset()
    texts: tuple[str,...] = ()
    vector_signatures: frozenset[bytes] = frozenset()


def _vector_signature(value):
    """Known exact numeric vector copy, independent of JSON number formatting."""
    if not isinstance(value,list) or not 1<=len(value)<=_MAX_DIMENSIONS:
        return None
    h=hashlib.sha256()
    for element in value:
        if type(element) not in (int,float):
            return None
        try:
            number=float(element)
        except (OverflowError,ValueError):
            return None
        if not math.isfinite(number):
            return None
        h.update(struct.pack(">d",number if number else 0.0))
    return h.digest()


def require_no_retired_vector_copy(value, signatures):
    """Refuse exact known vectors, including whole strict JSON text copies.

    Ordinary prose and non-JSON text are not interpreted as encoded vectors.
    The existing literal-source checks remain separate. A bounded amount of
    nested JSON decoding is supported, including object keys; unsupported
    duplicate/nonfinite JSON or excessive decoding fails closed. This is
    exact numeric identity, not general encoding or semantic closure.
    """
    if not signatures:
        return
    remaining_chars = _MAX_COPY_JSON_CHARS
    pending = [(value, 0)]
    while pending:
        item, decodings = pending.pop()
        if isinstance(item, list):
            signature = _vector_signature(item)
            if signature is not None and signature in signatures:
                raise CompositeDeletionError("retained data contains an exact retired embedding vector")
            pending.extend((child, decodings) for child in item)
        elif isinstance(item, dict):
            for key, child in item.items():
                pending.append((key, decodings))
                pending.append((child, decodings))
        elif isinstance(item, str):
            # Parse only a whole candidate JSON container/string, never a
            # vector-looking substring of prose or an arbitrary encoding.
            text = item.strip()
            if len(text) < 2 or (text[0], text[-1]) not in {
                ("[", "]"), ("{", "}"), ('"', '"'),
            }:
                continue
            remaining_chars -= len(text)
            if remaining_chars < 0 or decodings >= _MAX_COPY_JSON_DECODINGS:
                raise CompositeDeletionError("retained JSON vector-copy review exceeds its decoding bound")
            try:
                decoded = _strict_receipt_json(text)
            except json.JSONDecodeError:
                # Not a complete JSON document; retain as ordinary text.
                continue
            except (ValueError, RecursionError, OverflowError):
                raise CompositeDeletionError("retained JSON vector-copy review is unsupported") from None
            pending.append((decoded, decodings + 1))


def require_reviewed_embedding_source(
    path: Path, stamps: dict, original: Sequence[HistoryEvent], retired: set[int],
    review: EmbeddingSourceReview | None,
):
    """Require exact caller-reviewed presence and source binding, no writes."""
    if path not in stamps:
        if review is not None:
            raise CompositeDeletionError("reviewed original embedding store is absent")
        return _ReviewedEmbeddingLineage()
    if not isinstance(review,EmbeddingSourceReview):
        raise CompositeDeletionError("explicit original embedding store review required")
    if _exact_database_digest(path,stamps[path])!=review.expected_file_sha256:
        raise CompositeDeletionError("original embedding file review is stale")
    sid=original[0].session_id
    wanted={(row.sequence,row.field):row.expected_row_sha256 for row in review.rows}
    hashes={review.expected_file_sha256}
    texts=set()
    signatures=set()
    total=0
    with _checked_snapshot(path) as db:
        cursor=db.execute("SELECT session_id,complete_through FROM indexed_sessions").fetchall()
        expected=[] if review.complete_through is None else [(sid,review.complete_through)]
        if (cursor!=expected or any(type(v[1]) is not int or not 0<=v[1]<=len(original) for v in cursor)):
            raise CompositeDeletionError("original embedding cursor is unverified")
        if db.execute("SELECT 1 FROM excluded_history_sequences LIMIT 1").fetchone():
            raise CompositeDeletionError("prior embedding exclusions are outside the first-generation review")
        for raw in db.execute("SELECT session_id,sequence,field,text_hash,vector_json FROM embeddings ORDER BY sequence,field"):
            session,seq,field,text_hash,vector_json=raw
            if (session!=sid or type(seq) is not int or not 1<=seq<=len(original)
                    or not isinstance(field,str) or not 1<=len(field)<=128 or not isinstance(text_hash,str)
                    or _HASH.fullmatch(text_hash) is None
                    or not isinstance(vector_json,str)):
                raise CompositeDeletionError("original embedding identity is unverified")
            source=original[seq-1]
            text=source.payload.get(field) if source.event_type=="agent_status" else None
            if (not isinstance(text,str) or not text.strip()
                    or hashlib.sha256(text.strip().encode("utf-8")).hexdigest()!=text_hash):
                raise CompositeDeletionError("original embedding differs from its canonical text source")
            encoded=vector_json.encode("utf-8")
            total+=len(encoded)
            if len(encoded)>_MAX_VECTOR_BYTES or total>_MAX_DB_BYTES:
                raise CompositeDeletionError("original embedding payload exceeds the review bound")
            vector=_strict_receipt_json(vector_json)
            signature=_vector_signature(vector)
            if signature is None:
                raise CompositeDeletionError("original embedding vector is invalid")
            row=dict(zip(("session_id","sequence","field","text_hash","vector_json"),raw))
            digest=hashlib.sha256(stable_json_dumps(row).encode("utf-8")).hexdigest()
            if wanted.pop((seq,field),None)!=digest:
                raise CompositeDeletionError("original embedding row review is missing or stale")
            hashes.update((digest,hashlib.sha256(encoded).hexdigest()))
            if seq in retired:
                hashes.add(text_hash)
                texts.update((text.strip(),vector_json))
                signatures.add(signature)
        if wanted:
            raise CompositeDeletionError("reviewed original embedding rows are absent")
    if _file_stamp(path,directory=False,max_bytes=_MAX_DB_BYTES)!=stamps[path]:
        raise CompositeDeletionError("original embedding store changed during review")
    return _ReviewedEmbeddingLineage(frozenset(hashes),tuple(sorted(texts)),frozenset(signatures))
