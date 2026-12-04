from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def managed_sqlite_connection(
    path: str | Path,
    *,
    pragmas: Sequence[str] = (),
    uri: bool = False,
    before_open: Callable[[], None] | None = None,
) -> Iterator[sqlite3.Connection]:
    """Commit/rollback and close each owned connection, including setup failures.

    sqlite3.Connection's own context manager handles transactions but does not
    close the connection; relying on cyclic garbage collection exhausts handles.
    """
    # A deferred context manager must recheck the caller's authority at
    # actual entry, before opening a database or setting write pragmas.
    if before_open is not None:
        before_open()
    connection = sqlite3.connect(path, timeout=30.0, uri=uri)
    try:
        connection.row_factory = sqlite3.Row
        for pragma in pragmas:
            connection.execute(pragma)
        with connection:
            yield connection
    finally:
        connection.close()


class UnsupportedSchemaVersionError(RuntimeError):
    """Raised instead of opening durable state written by newer code."""


def apply_sqlite_migrations(
    connection: sqlite3.Connection,
    *,
    store_name: str,
    migrations: Sequence[Sequence[str]],
) -> int:
    """Apply ordered, idempotent migrations under one owned writer transaction.

    The caller must not share this connection concurrently or have an active
    transaction when an upgrade is required. Explicit SQL transaction control
    is intentional: Connection.commit()/rollback() are no-ops when Python's
    autocommit=True. Any exception before commit, including cancellation,
    releases the transaction owned here. An interruption after a successful
    COMMIT cannot undo it; the durable version is authoritative on retry.
    """
    current = int(connection.execute("PRAGMA user_version").fetchone()[0])
    target = len(migrations)
    if current > target:
        raise UnsupportedSchemaVersionError(
            f"{store_name} schema version {current} is newer than supported version {target}"
        )
    if current == target:
        return current

    if connection.in_transaction:
        raise sqlite3.OperationalError(
            f"{store_name} migration requires a connection without an active transaction"
        )
    try:
        # Keep BEGIN inside the exception boundary: an interruption can be
        # delivered after SQLite acquires its writer lock but before execute
        # returns. Never roll back a pre-existing caller transaction.
        connection.execute("BEGIN IMMEDIATE")
        locked_version = int(connection.execute("PRAGMA user_version").fetchone()[0])
        if locked_version > target:
            raise UnsupportedSchemaVersionError(
                f"{store_name} schema version {locked_version} is newer than "
                f"supported version {target}"
            )
        for version in range(locked_version + 1, target + 1):
            for statement in migrations[version - 1]:
                connection.execute(statement)
            connection.execute(f"PRAGMA user_version={version}")
        connection.execute("COMMIT")
    except BaseException:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise
    return target
