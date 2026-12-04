from __future__ import annotations

from contextlib import AbstractContextManager

import json
import math
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence
from concurrent.futures import ThreadPoolExecutor, Future

import requests

from swaag.events import DELETION_CANDIDATE_MANIFEST
from swaag.sqlite_schema import apply_sqlite_migrations, managed_sqlite_connection
from swaag.utils import validate_storage_identifier


_EMBEDDING_INDEX_MIGRATIONS = (
    (
        """
        CREATE TABLE IF NOT EXISTS embeddings (
            session_id TEXT NOT NULL,
            sequence INTEGER NOT NULL,
            field TEXT NOT NULL,
            text_hash TEXT NOT NULL,
            vector_json TEXT NOT NULL,
            PRIMARY KEY(session_id, sequence, field)
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS embeddings_session_sequence
        ON embeddings(session_id, sequence)
        """,
        """
        CREATE TABLE IF NOT EXISTS indexed_sessions (
            session_id TEXT PRIMARY KEY,
            complete_through INTEGER NOT NULL
        )
        """,
    ),
    (
        """
        CREATE TABLE excluded_history_sequences (
            session_id TEXT NOT NULL,
            sequence INTEGER NOT NULL CHECK(sequence > 0),
            PRIMARY KEY(session_id, sequence)
        )
        """,
        """
        CREATE TRIGGER embedding_exclusion_immutable_update
        BEFORE UPDATE ON excluded_history_sequences
        BEGIN SELECT RAISE(ABORT, 'history exclusion is immutable'); END
        """,
        """
        CREATE TRIGGER embedding_exclusion_immutable_delete
        BEFORE DELETE ON excluded_history_sequences
        BEGIN SELECT RAISE(ABORT, 'history exclusion is immutable'); END
        """,
        """
        CREATE TRIGGER embedding_excluded_insert
        BEFORE INSERT ON embeddings
        WHEN EXISTS (SELECT 1 FROM excluded_history_sequences
                     WHERE session_id=NEW.session_id AND sequence=NEW.sequence)
        BEGIN SELECT RAISE(IGNORE); END
        """,
        """
        CREATE TRIGGER embedding_excluded_update
        BEFORE UPDATE ON embeddings
        WHEN EXISTS (SELECT 1 FROM excluded_history_sequences
                     WHERE session_id=NEW.session_id AND sequence=NEW.sequence)
        BEGIN SELECT RAISE(IGNORE); END
        """,
    ),
)


class EmbeddingProvider(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass(slots=True)
class OpenAICompatibleEmbeddingProvider:
    base_url: str
    endpoint: str
    model: str
    timeout_seconds: float = 30.0

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        response = requests.post(
            self.base_url.rstrip("/") + "/" + self.endpoint.lstrip("/"),
            json={"model": self.model, "input": list(texts)},
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        rows = sorted(payload.get("data", []), key=lambda item: int(item.get("index", 0)))
        vectors = [list(map(float, item["embedding"])) for item in rows]
        if len(vectors) != len(texts):
            raise RuntimeError(f"Embedding endpoint returned {len(vectors)} vectors for {len(texts)} texts")
        return vectors


@dataclass(slots=True, frozen=True)
class EmbeddingMatch:
    session_id: str
    sequence: int
    field: str
    score: float


class DerivedEmbeddingIndex:
    """Rebuildable, non-authoritative semantic index over exact history events."""

    def __init__(self, root: Path, provider: EmbeddingProvider):
        self.root = Path(root).expanduser()
        self.path = self.root / "derived_embeddings.sqlite3"
        self.provider = provider
        self._candidate_quarantined = False
        self._require_not_deletion_candidate()
        self.root.mkdir(parents=True, exist_ok=True)
        self._init()

    def _require_not_deletion_candidate(self) -> None:
        if os.path.lexists(self.path.parent / DELETION_CANDIDATE_MANIFEST):
            self._candidate_quarantined = True
        if self._candidate_quarantined:
            raise RuntimeError("Staged history deletion candidate is quarantined")

    def _connect(self) -> AbstractContextManager[sqlite3.Connection]:
        self._require_not_deletion_candidate()
        return managed_sqlite_connection(
            self.path,
            before_open=self._require_not_deletion_candidate,
            pragmas=('PRAGMA journal_mode=WAL', 'PRAGMA synchronous=NORMAL'),
        )

    def _init(self) -> None:
        with self._connect() as connection:
            apply_sqlite_migrations(
                connection,
                store_name="derived embedding index",
                migrations=_EMBEDDING_INDEX_MIGRATIONS,
            )

    @staticmethod
    def _hash_text(text: str) -> str:
        import hashlib
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


    def complete_through(self, session_id: str) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT complete_through FROM indexed_sessions WHERE session_id=?",
                (session_id,),
            ).fetchone()
        return int(row[0]) if row is not None else 0

    def mark_complete_through(self, session_id: str, sequence: int) -> None:
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO indexed_sessions(session_id,complete_through) VALUES(?,?)
                ON CONFLICT(session_id) DO UPDATE SET complete_through=MAX(indexed_sessions.complete_through, excluded.complete_through)""",
                (session_id, int(sequence)),
            )

    @staticmethod
    def _excluded(connection: sqlite3.Connection, session_id: str, sequence: int) -> bool:
        return connection.execute(
            "SELECT 1 FROM excluded_history_sequences WHERE session_id=? AND sequence=?",
            (session_id, sequence),
        ).fetchone() is not None

    def purge_deleted_sequences(self, session_id: str, sequences: Sequence[int]) -> int:
        """Internal component of an authorized deletion transaction, not user deletion.

        Store only exact event identities, remove all their derived fields, and
        permanently reject stale asynchronous or rebuild writes for those
        identities. The caller must determine the complete dependency closure
        and coordinate quiescence of external providers and other stores.
        """
        session_id = validate_storage_identifier(session_id, label="session_id")
        if not sequences or any(type(seq) is not int or not 1 <= seq < 2**63 for seq in sequences):
            raise ValueError("deletion requires positive exact event sequences")
        identities = [(session_id, seq) for seq in sorted(set(sequences))]
        with self._connect() as connection:
            connection.execute("PRAGMA secure_delete=ON")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("BEGIN IMMEDIATE")
            connection.executemany(
                "INSERT OR IGNORE INTO excluded_history_sequences VALUES (?, ?)", identities)
            removed = connection.executemany(
                "DELETE FROM embeddings WHERE session_id=? AND sequence=?", identities)
            return removed.rowcount

    def upsert(self, session_id: str, sequence: int, field: str, text: str) -> bool:
        text = text.strip()
        if not text:
            return False
        # The first check avoids submitting already excluded text to a model.
        # A provider call already in flight cannot be recalled here; the second
        # check prevents its result from recreating a deleted local derivative.
        with self._connect() as connection:
            if self._excluded(connection, session_id, sequence):
                return False
        self._require_not_deletion_candidate()
        vector = self.provider.embed([text])[0]
        if not vector:
            raise ValueError("Embedding vector must not be empty")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if self._excluded(connection, session_id, sequence):
                return False
            cursor = connection.execute(
                """
                INSERT INTO embeddings(session_id, sequence, field, text_hash, vector_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id, sequence, field) DO UPDATE SET
                    text_hash=excluded.text_hash, vector_json=excluded.vector_json
                """,
                (session_id, sequence, field, self._hash_text(text), json.dumps(vector, separators=(",", ":"))),
            )
            return cursor.rowcount == 1

    def rebuild_session(
        self,
        session_id: str,
        records: Sequence[tuple[int, str, str]],
    ) -> int:
        """records are (sequence, field, text); canonical history remains elsewhere."""
        with self._connect() as connection:
            connection.execute("DELETE FROM embeddings WHERE session_id=?", (session_id,))
            connection.execute("DELETE FROM indexed_sessions WHERE session_id=?", (session_id,))
        count = 0
        highest = 0
        for sequence, field, text in records:
            highest = max(highest, int(sequence))
            if text.strip() and self.upsert(session_id, sequence, field, text):
                count += 1
        if highest:
            self.mark_complete_through(session_id, highest)
        return count

    @staticmethod
    def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
        if len(a) != len(b) or not a:
            return -1.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return dot / (na * nb) if na and nb else -1.0

    def search(self, query: str, *, session_id: str | None = None, limit: int = 8) -> list[EmbeddingMatch]:
        if limit <= 0:
            return []
        self._require_not_deletion_candidate()
        query_vector = self.provider.embed([query])[0]
        sql = (
            "SELECT e.session_id, e.sequence, e.field, e.vector_json FROM embeddings e "
            "WHERE NOT EXISTS (SELECT 1 FROM excluded_history_sequences x "
            "WHERE x.session_id=e.session_id AND x.sequence=e.sequence)"
        )
        params: tuple[object, ...] = ()
        if session_id is not None:
            sql += " AND e.session_id=?"
            params = (session_id,)
        with self._connect() as connection:
            rows = connection.execute(sql, params).fetchall()
        matches = [
            EmbeddingMatch(
                session_id=str(row["session_id"]),
                sequence=int(row["sequence"]),
                field=str(row["field"]),
                score=self._cosine(query_vector, json.loads(str(row["vector_json"]))),
            )
            for row in rows
        ]
        matches.sort(key=lambda item: (item.score, item.sequence), reverse=True)
        return matches[:limit]


class AsyncEmbeddingIndexer:
    """Best-effort background derived indexer; canonical event persistence never waits on it."""

    def __init__(self, index: DerivedEmbeddingIndex, fields: Sequence[str]):
        self.index = index
        self.fields = tuple(fields)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="swaag-embeddings")
        self._last_future: Future[object] | None = None

    def submit(self, event) -> None:
        self._last_future = self._executor.submit(self._index_event, event)

    def _index_event(self, event) -> None:
        if event.event_type == "agent_status":
            for field in self.fields:
                value = event.payload.get(field)
                if isinstance(value, str) and value.strip():
                    self.index.upsert(event.session_id, event.sequence, field, value)
        self.index.mark_complete_through(event.session_id, event.sequence)

    def flush(self, timeout: float | None = None) -> None:
        if self._last_future is not None:
            self._last_future.result(timeout=timeout)

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=False)
