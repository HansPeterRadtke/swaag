"""Real SQLite schema changes must survive cancellation only as a whole."""
from contextlib import closing
import sqlite3

import pytest

from swaag.sqlite_schema import apply_sqlite_migrations, managed_sqlite_connection


MIGRATIONS = (
    ("CREATE TABLE durable(value TEXT NOT NULL)",
     "INSERT INTO durable VALUES ('first')"),
    ("CREATE TABLE second(value TEXT NOT NULL)",),
)


def schema(db):
    return (db.execute("PRAGMA user_version").fetchone()[0],
            tuple(r[0] for r in db.execute(
                "SELECT name FROM sqlite_schema WHERE type='table' ORDER BY name")))


class InterruptedConnection(sqlite3.Connection):
    """Raise after real SQL execution, modelling delivery of an interruption."""
    fail_after = None
    failure = KeyboardInterrupt

    def execute(self, sql, parameters=()):
        result = super().execute(sql, parameters)
        if sql == self.fail_after:
            self.fail_after = None
            raise self.failure("fixture interruption after SQL")
        return result


@pytest.mark.parametrize("statement", ["BEGIN IMMEDIATE", MIGRATIONS[0][0],
                                      "PRAGMA user_version=1", MIGRATIONS[1][0]])
@pytest.mark.parametrize("failure", [KeyboardInterrupt, SystemExit])
def test_interrupt_rolls_back_owned_migration_even_on_reused_connection(tmp_path, statement, failure):
    p=tmp_path/"interrupted.sqlite3"
    with closing(sqlite3.connect(p,factory=InterruptedConnection)) as db:
        db.execute("CREATE TABLE unrelated(value TEXT)")
        db.execute("INSERT INTO unrelated VALUES ('preserve')")
        db.commit()
        db.fail_after=statement
        db.failure=failure
        with pytest.raises(failure,match="fixture interruption"):
            apply_sqlite_migrations(db,store_name="fixture",migrations=MIGRATIONS)
        assert not db.in_transaction
        assert schema(db)==(0,("unrelated",))
        # A later legitimate caller commit must not commit partial migration.
        db.execute("INSERT INTO unrelated VALUES ('later')")
        db.commit()
    with closing(sqlite3.connect(p)) as db:
        assert schema(db)==(0,("unrelated",))
        assert list(db.execute("SELECT value FROM unrelated ORDER BY rowid"))==[("preserve",),("later",)]
        assert apply_sqlite_migrations(db,store_name="fixture",migrations=MIGRATIONS)==2
        assert not db.in_transaction
    with closing(sqlite3.connect(p)) as db:
        assert schema(db)==(2,("durable","second","unrelated"))
        assert list(db.execute("SELECT value FROM durable"))==[("first",)]


@pytest.mark.skipif(not hasattr(sqlite3,"LEGACY_TRANSACTION_CONTROL"),reason="Python >=3.12 autocommit API")
def test_explicit_autocommit_true_migration_is_durable_on_return(tmp_path):
    p=tmp_path/"autocommit.sqlite3"
    with closing(sqlite3.connect(p,autocommit=True)) as db:
        assert apply_sqlite_migrations(db,store_name="fixture",migrations=MIGRATIONS)==2
        assert not db.in_transaction
        with closing(sqlite3.connect(p)) as independent:
            assert schema(independent)==(2,("durable","second"))
            assert list(independent.execute("SELECT value FROM durable"))==[("first",)]
    with closing(sqlite3.connect(p)) as db:
        assert schema(db)==(2,("durable","second"))


@pytest.mark.skipif(not hasattr(sqlite3,"LEGACY_TRANSACTION_CONTROL"),reason="Python >=3.12 autocommit API")
def test_explicit_autocommit_true_failure_releases_writer_and_partial_schema(tmp_path):
    p=tmp_path/"autocommit-failure.sqlite3"
    with closing(sqlite3.connect(p,autocommit=True)) as db:
        with pytest.raises(sqlite3.OperationalError):
            apply_sqlite_migrations(db,store_name="fixture",
                migrations=((MIGRATIONS[0][0],"INVALID SQL"),))
        assert not db.in_transaction
        assert schema(db)==(0,())
        with closing(sqlite3.connect(p,timeout=0.1)) as independent:
            independent.execute("BEGIN IMMEDIATE")
            independent.rollback()
            assert schema(independent)==(0,())


def test_existing_caller_transaction_is_not_rolled_back_or_committed(tmp_path):
    p=tmp_path/"caller.sqlite3"
    with closing(sqlite3.connect(p)) as db:
        db.execute("CREATE TABLE unrelated(value TEXT)")
        db.execute("INSERT INTO unrelated VALUES ('pending')")
        assert db.in_transaction
        with pytest.raises(sqlite3.OperationalError):
            apply_sqlite_migrations(db,store_name="fixture",migrations=MIGRATIONS)
        assert db.in_transaction
        assert list(db.execute("SELECT value FROM unrelated"))==[("pending",)]
        with closing(sqlite3.connect(p)) as independent:
            assert schema(independent)==(0,("unrelated",))
            assert list(independent.execute("SELECT value FROM unrelated"))==[]
        db.rollback()
    with closing(sqlite3.connect(p)) as db:
        assert list(db.execute("SELECT value FROM unrelated"))==[]


def test_failed_deferred_commit_rolls_back_all_versions(tmp_path):
    p=tmp_path/"constraint.sqlite3"
    with closing(sqlite3.connect(p)) as db:
        db.execute("PRAGMA foreign_keys=ON")
        with pytest.raises(sqlite3.IntegrityError):
            apply_sqlite_migrations(db,store_name="fixture",migrations=(
                ("CREATE TABLE parent(id INTEGER PRIMARY KEY)",),
                ("CREATE TABLE child(id INTEGER REFERENCES parent(id) DEFERRABLE INITIALLY DEFERRED)",
                 "INSERT INTO child VALUES (7)")))
        assert not db.in_transaction and schema(db)==(0,())
    with closing(sqlite3.connect(p)) as db:
        assert schema(db)==(0,())


def test_managed_connection_cancellation_leaves_committed_prefix(tmp_path):
    p=tmp_path/"owned.sqlite3"
    with managed_sqlite_connection(p) as db:
        db.execute("CREATE TABLE durable(value TEXT)")
        db.execute("INSERT INTO durable VALUES ('committed')")
    with pytest.raises(KeyboardInterrupt):
        with managed_sqlite_connection(p) as db:
            db.execute("INSERT INTO durable VALUES ('uncommitted')")
            raise KeyboardInterrupt("fixture")
    with closing(sqlite3.connect(p)) as db:
        assert list(db.execute("SELECT value FROM durable"))==[("committed",)]


def test_interruption_after_actual_commit_leaves_complete_version_for_retry(tmp_path):
    p=tmp_path/"committed-before-interruption.sqlite3"
    with closing(sqlite3.connect(p,factory=InterruptedConnection)) as db:
        db.fail_after="COMMIT"
        with pytest.raises(KeyboardInterrupt):
            apply_sqlite_migrations(db,store_name="fixture",migrations=MIGRATIONS)
        assert not db.in_transaction
        assert schema(db)==(2,("durable","second"))
        assert apply_sqlite_migrations(db,store_name="fixture",migrations=MIGRATIONS)==2
        assert list(db.execute("SELECT value FROM durable"))==[("first",)]
    with closing(sqlite3.connect(p)) as db:
        assert schema(db)==(2,("durable","second"))


def test_legacy_isolation_level_none_uses_real_explicit_transaction(tmp_path):
    p=tmp_path/"legacy-autocommit.sqlite3"
    with closing(sqlite3.connect(p,isolation_level=None)) as db:
        assert apply_sqlite_migrations(db,store_name="fixture",migrations=MIGRATIONS)==2
        assert not db.in_transaction
    with closing(sqlite3.connect(p)) as db:
        assert schema(db)==(2,("durable","second"))


@pytest.mark.skipif(not hasattr(sqlite3,"LEGACY_TRANSACTION_CONTROL"),reason="Python >=3.12 autocommit API")
def test_always_open_caller_transaction_is_not_owned_by_migration(tmp_path):
    p=tmp_path/"always-open.sqlite3"
    with closing(sqlite3.connect(p,autocommit=False)) as db:
        assert db.in_transaction
        db.execute("CREATE TABLE unrelated(value TEXT)")
        db.execute("INSERT INTO unrelated VALUES ('pending')")
        with pytest.raises(sqlite3.OperationalError,match="active transaction"):
            apply_sqlite_migrations(db,store_name="fixture",migrations=MIGRATIONS)
        assert db.in_transaction and schema(db)==(0,("unrelated",))
        assert list(db.execute("SELECT value FROM unrelated"))==[("pending",)]
        db.rollback()
    with closing(sqlite3.connect(p)) as db:
        assert schema(db)==(0,())
