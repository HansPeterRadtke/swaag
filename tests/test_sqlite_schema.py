from __future__ import annotations

import hashlib
import sqlite3

import pytest

from swaag.communication import CommunicationStore, _COMMUNICATION_STORE_MIGRATIONS
from swaag.delegated_tools import DelegatedToolStore
from swaag.embedding_index import DerivedEmbeddingIndex
from swaag.history import HistoryStore
from swaag.history_archive import HistoryArchiveStore
from swaag.inference import InferenceRequestCoordinator
from swaag.orchestration import OrchestrationStore
from swaag.orchestrator_operations import OrchestratorOperations
from swaag.preemption import ModelPreemptionCoordinator
from swaag.prompt_instruction_store import PromptInstructionStore
from swaag.shared_state import SharedStateConflictError
from swaag.sqlite_schema import (
    UnsupportedSchemaVersionError,
    apply_sqlite_migrations,
)
from swaag.workers import WorkerStore


class _Embeddings:
    def embed(self, texts):
        return [[1.0] for _text in texts]


def _version(path) -> int:
    with sqlite3.connect(path) as connection:
        return int(connection.execute("PRAGMA user_version").fetchone()[0])


def test_migrations_adopt_unversioned_state_without_losing_rows(tmp_path) -> None:
    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE durable(value TEXT NOT NULL)")
        connection.execute("INSERT INTO durable VALUES ('preserved')")

    with sqlite3.connect(path) as connection:
        version = apply_sqlite_migrations(
            connection,
            store_name="test store",
            migrations=(
                ("CREATE TABLE IF NOT EXISTS durable(value TEXT NOT NULL)",),
                ("CREATE INDEX IF NOT EXISTS durable_value ON durable(value)",),
            ),
        )
        rows = connection.execute("SELECT value FROM durable").fetchall()

    assert version == 2
    assert _version(path) == 2
    assert rows == [("preserved",)]


def test_migration_failure_rolls_back_schema_and_version(tmp_path) -> None:
    path = tmp_path / "rollback.sqlite3"
    with sqlite3.connect(path) as connection:
        with pytest.raises(sqlite3.OperationalError):
            apply_sqlite_migrations(
                connection,
                store_name="test store",
                migrations=(("CREATE TABLE first(value TEXT)", "INVALID SQL"),),
            )
        tables = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()

    assert tables == []
    assert _version(path) == 0


def test_newer_durable_schema_is_rejected_without_mutation(tmp_path) -> None:
    path = tmp_path / "future.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA user_version=9")
        with pytest.raises(UnsupportedSchemaVersionError, match="newer than supported"):
            apply_sqlite_migrations(
                connection,
                store_name="test store",
                migrations=(("CREATE TABLE current(value TEXT)",),),
            )
        assert connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall() == []


def test_all_runtime_sqlite_stores_record_explicit_schema_versions(
    tmp_path, make_config
) -> None:
    sessions = tmp_path / "sessions"
    communication = CommunicationStore(sessions)
    workers = WorkerStore(sessions)
    history = HistoryStore(sessions)
    archives = HistoryArchiveStore(sessions)
    inference = InferenceRequestCoordinator(
        sessions,
        backend_key="test",
        capacity_resolver=lambda: (1, "test"),
    )
    preemption = ModelPreemptionCoordinator(sessions)
    embeddings = DerivedEmbeddingIndex(sessions, _Embeddings())
    operations = OrchestratorOperations(sessions)
    prompt_instructions = PromptInstructionStore(sessions, make_config())
    delegated_tools = DelegatedToolStore(sessions)
    orchestration = OrchestrationStore(sessions)

    assert _version(communication.path) == 6
    assert _version(workers.path) == 6
    assert _version(history.sqlite_history_path()) == 3
    assert _version(archives.catalog_path) == 1
    assert _version(inference.path) == 2
    assert _version(preemption.path) == 1
    assert _version(embeddings.path) == 2
    assert _version(operations.path) == 2
    assert _version(prompt_instructions.path) == 1
    assert _version(delegated_tools.path) == 1
    assert _version(orchestration.path) == 6


def test_communication_stream_bounds_migration_preserves_protocol_mappings(
    tmp_path,
) -> None:
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    path = sessions / "communication.sqlite3"
    with sqlite3.connect(path) as connection:
        apply_sqlite_migrations(
            connection,
            store_name="communication store",
            migrations=_COMMUNICATION_STORE_MIGRATIONS[:2],
        )
        connection.execute(
            """
            INSERT INTO protocol_messages(
                protocol, external_message_id, external_context_id,
                worker_id, created_at
            ) VALUES ('open_webui', 'message-1', 'chat-1', 'worker-1', 'now')
            """
        )

    store = CommunicationStore(sessions)

    assert _version(path) == 6
    assert store.protocol_message_bounds("open_webui", "message-1") == (
        "chat-1",
        "worker-1",
        0,
        None,
    )


def test_protocol_state_snapshots_are_exact_idempotent_and_inherited(tmp_path) -> None:
    store = CommunicationStore(tmp_path / "sessions")
    first = store.bind_protocol_state(
        "ag_ui",
        "thread-1",
        "run-1",
        state={"nested": {"value": 3}, "items": [1, 2]},
        client_supplied=True,
    )
    store.record_protocol_message(
        "ag_ui", "run-1", "thread-1", "worker-1"
    )
    duplicate = store.bind_protocol_state(
        "ag_ui",
        "thread-1",
        "run-1",
        state={"ignored": True},
        client_supplied=True,
    )
    updated = store.apply_protocol_state_patch(
        "ag_ui",
        "thread-1",
        source_session_id="session-1",
        source_call_id="call-1",
        base_revision=first.revision,
        base_state_sha256=first.state_sha256,
        patch=[
            {"op": "test", "path": "/nested/value", "value": 3},
            {"op": "replace", "path": "/nested/value", "value": 4},
            {"op": "add", "path": "/items/-", "value": 5},
            {"op": "copy", "from": "/nested/value", "path": "/copied"},
            {"op": "move", "from": "/copied", "path": "/moved"},
            {"op": "remove", "path": "/items/0"},
        ],
    )
    repeated_update = store.apply_protocol_state_patch(
        "ag_ui",
        "thread-1",
        source_session_id="session-1",
        source_call_id="call-1",
        base_revision=first.revision,
        base_state_sha256=first.state_sha256,
        patch=[
            {"op": "test", "path": "/nested/value", "value": 3},
            {"op": "replace", "path": "/nested/value", "value": 4},
            {"op": "add", "path": "/items/-", "value": 5},
            {"op": "copy", "from": "/nested/value", "path": "/copied"},
            {"op": "move", "from": "/copied", "path": "/moved"},
            {"op": "remove", "path": "/items/0"},
        ],
    )
    linked = store.link_protocol_state_history(
        "ag_ui",
        "call-1",
        source_session_id="session-1",
        sequence=17,
        event_hash="a" * 64,
    )
    inherited = store.bind_protocol_state(
        "ag_ui",
        "thread-1",
        "run-2",
        state=None,
        client_supplied=False,
    )

    assert duplicate == first
    assert repeated_update == updated
    assert updated.revision == 2
    assert updated.source_kind == "agent_patch"
    assert updated.state == {"nested": {"value": 4}, "items": [2, 5], "moved": 4}
    assert updated.base_revision == first.revision
    assert updated.base_state_sha256 == first.state_sha256
    assert updated.patch_sha256 is not None
    assert linked.history_event_sequence == 17
    assert linked.history_event_hash == "a" * 64
    assert inherited.revision == 3
    assert inherited.state == updated.state
    assert inherited.state_sha256 == updated.state_sha256
    assert inherited.client_supplied is False
    assert inherited.base_revision == updated.revision
    assert inherited.base_state_sha256 == updated.state_sha256

    with pytest.raises(SharedStateConflictError) as stale:
        store.apply_protocol_state_patch(
            "ag_ui",
            "thread-1",
            source_session_id="session-1",
            source_call_id="call-stale",
            base_revision=first.revision,
            base_state_sha256=first.state_sha256,
            patch=[{"op": "add", "path": "/late", "value": True}],
        )
    assert stale.value.current == linked


def test_protocol_state_integrity_rejects_tampered_state_and_patch(tmp_path) -> None:
    store = CommunicationStore(tmp_path / "sessions")
    first = store.bind_protocol_state(
        "ag_ui",
        "thread-1",
        "run-1",
        state={"value": 1},
        client_supplied=True,
    )
    store.record_protocol_message("ag_ui", "run-1", "thread-1", "worker-1")
    updated = store.apply_protocol_state_patch(
        "ag_ui",
        "thread-1",
        source_session_id="session-1",
        source_call_id="call-1",
        base_revision=first.revision,
        base_state_sha256=first.state_sha256,
        patch=[{"op": "replace", "path": "/value", "value": 2}],
    )

    with sqlite3.connect(store.path) as connection:
        connection.execute(
            """
            UPDATE protocol_state_snapshots SET patch_json='[]'
            WHERE protocol='ag_ui' AND source_call_id='call-1'
            """
        )
    with pytest.raises(RuntimeError, match="patch hash"):
        store.latest_protocol_state("ag_ui", "thread-1")

    with sqlite3.connect(store.path) as connection:
        connection.execute(
            """
            UPDATE protocol_state_snapshots
            SET patch_json=?, state_json='{"value":3}'
            WHERE protocol='ag_ui' AND source_call_id='call-1'
            """,
            (CommunicationStore._canonical_state_json(list(updated.patch or ())),),
        )
    with pytest.raises(RuntimeError, match="snapshot hash"):
        store.latest_protocol_state("ag_ui", "thread-1")


def test_shared_state_migration_preserves_existing_client_snapshot(tmp_path) -> None:
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    path = sessions / "communication.sqlite3"
    state_json = '{"nested":{"value":7}}'
    state_sha256 = hashlib.sha256(state_json.encode()).hexdigest()
    with sqlite3.connect(path) as connection:
        apply_sqlite_migrations(
            connection,
            store_name="communication store",
            migrations=_COMMUNICATION_STORE_MIGRATIONS[:4],
        )
        connection.execute(
            """
            INSERT INTO protocol_contexts(
                protocol, external_context_id, worker_id, created_at, updated_at
            ) VALUES ('ag_ui', 'thread-1', 'worker-1', 'now', 'now')
            """
        )
        connection.execute(
            """
            INSERT INTO protocol_messages(
                protocol, external_message_id, external_context_id,
                worker_id, created_at
            ) VALUES ('ag_ui', 'run-1', 'thread-1', 'worker-1', 'now')
            """
        )
        connection.execute(
            """
            INSERT INTO protocol_state_snapshots(
                protocol, external_context_id, revision, external_message_id,
                state_json, state_sha256, client_supplied, created_at
            ) VALUES ('ag_ui', 'thread-1', 1, 'run-1', ?, ?, 1, 'now')
            """,
            (state_json, state_sha256),
        )

    store = CommunicationStore(sessions)
    snapshot = store.latest_protocol_state("ag_ui", "thread-1")

    assert _version(path) == 6
    assert snapshot is not None
    assert snapshot.source_kind == "client_snapshot"
    assert snapshot.source_id == "run-1"
    assert snapshot.state == {"nested": {"value": 7}}


def test_worker_lifecycle_option_migrations_preserve_existing_rows(tmp_path) -> None:
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    path = sessions / "workers.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            CREATE TABLE workers (
                worker_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL UNIQUE,
                objective TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                started_at TEXT,
                completed_at TEXT,
                archived_at TEXT,
                result TEXT,
                error TEXT,
                run_count INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        connection.execute(
            """
            INSERT INTO workers(
                worker_id, session_id, objective, status, created_at, updated_at
            ) VALUES ('worker_old', 'session_old', 'preserved', 'created', 'now', 'now')
            """
        )
        connection.execute("PRAGMA user_version=2")

    store = WorkerStore(sessions)
    record = store.get("worker_old")

    assert _version(store.path) == 6
    assert record.objective == "preserved"
    assert record.completion_mode == "natural"
    assert record.presentation_modes == []
    assert record.inference_weight == 1.0
    assert record.model_key == "default"


@pytest.mark.parametrize('store_name', [
    'communication', 'workers', 'history', 'archives', 'inference',
    'preemption', 'embeddings', 'prompt_instructions', 'delegated_tools', 'orchestration',
])
def test_store_connection_closes_without_garbage_collection(tmp_path, make_config, store_name):
    """Retain the connection reference: closure must not depend on GC timing."""
    stores = {
        'communication': lambda: CommunicationStore(tmp_path)._connect,
        'workers': lambda: WorkerStore(tmp_path)._connect,
        'history': lambda: HistoryStore(tmp_path)._sqlite_connect,
        'archives': lambda: HistoryArchiveStore(tmp_path)._catalog,
        'inference': lambda: InferenceRequestCoordinator(
            tmp_path, backend_key='test', capacity_resolver=lambda: (1, 'test'))._connect,
        'preemption': lambda: ModelPreemptionCoordinator(tmp_path)._connect,
        'embeddings': lambda: DerivedEmbeddingIndex(tmp_path, _Embeddings())._connect,
        'prompt_instructions': lambda: PromptInstructionStore(tmp_path, make_config())._connect,
        'delegated_tools': lambda: DelegatedToolStore(tmp_path)._connect,
        'orchestration': lambda: OrchestrationStore(tmp_path)._connect,
    }
    connect = stores[store_name]()
    with connect() as successful:
        assert successful.execute('SELECT 1').fetchone()[0] == 1
    with pytest.raises(sqlite3.ProgrammingError, match='closed'):
        successful.execute('SELECT 1')
    with pytest.raises(RuntimeError, match='operation failed'):
        with connect() as failed:
            raise RuntimeError('operation failed')
    with pytest.raises(sqlite3.ProgrammingError, match='closed'):
        failed.execute('SELECT 1')


def test_owned_connection_preserves_commit_and_rollback(tmp_path):
    from swaag.sqlite_schema import managed_sqlite_connection
    path = tmp_path / 'transactions.sqlite3'
    with managed_sqlite_connection(path) as connection:
        connection.execute('CREATE TABLE records(value TEXT)')
        connection.execute("INSERT INTO records VALUES ('accepted')")
    with pytest.raises(RuntimeError):
        with managed_sqlite_connection(path) as connection:
            connection.execute("INSERT INTO records VALUES ('rejected')")
            raise RuntimeError('abort')
    with managed_sqlite_connection(path) as connection:
        assert [row[0] for row in connection.execute('SELECT value FROM records')] == ['accepted']


def test_owned_connection_closes_when_configuration_fails(tmp_path, monkeypatch):
    from swaag.sqlite_schema import managed_sqlite_connection
    original = sqlite3.connect
    opened = []
    def track(*args, **kwargs):
        connection = original(*args, **kwargs)
        opened.append(connection)
        return connection
    monkeypatch.setattr(sqlite3, 'connect', track)
    with pytest.raises(sqlite3.OperationalError):
        with managed_sqlite_connection(tmp_path / 'setup.sqlite3', pragmas=('INVALID SQL',)):
            pytest.fail('invalid connection configuration must not be admitted')
    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError, match='closed'):
        opened[0].execute('SELECT 1')


def test_background_backlog_migration_preserves_existing_plan(tmp_path):
    from swaag.orchestration import _ORCHESTRATION_MIGRATIONS
    from swaag.sqlite_schema import managed_sqlite_connection
    path = tmp_path / 'orchestration.sqlite3'
    with managed_sqlite_connection(path) as connection:
        apply_sqlite_migrations(connection, store_name='orchestration',
                                migrations=_ORCHESTRATION_MIGRATIONS[:4])
        connection.execute('''INSERT INTO orchestration_plans
            (plan_id,objective,status,created_at,updated_at,revision)
            VALUES ('existing','preserve this plan','draft','before','before',7)''')
        before = dict(connection.execute('SELECT * FROM orchestration_plans').fetchone())
    store = OrchestrationStore(tmp_path)
    with store._connect() as connection:
        assert connection.execute('PRAGMA user_version').fetchone()[0] == 6
        assert dict(connection.execute('SELECT * FROM orchestration_plans').fetchone()) == before
        assert connection.execute('SELECT COUNT(*) FROM orchestration_backlog').fetchone()[0] == 0


def test_continuous_node_migration_preserves_legacy_node_and_default_mode(tmp_path):
    from swaag.orchestration import _ORCHESTRATION_MIGRATIONS
    from swaag.sqlite_schema import managed_sqlite_connection
    path = tmp_path / 'orchestration.sqlite3'
    with managed_sqlite_connection(path) as connection:
        apply_sqlite_migrations(connection, store_name='orchestration', migrations=_ORCHESTRATION_MIGRATIONS[:5])
        connection.execute('''INSERT INTO orchestration_plans
            (plan_id,objective,status,created_at,updated_at,revision)
            VALUES ('legacy','preserve','draft','before','before',9)''')
        connection.execute('''INSERT INTO orchestration_nodes VALUES
            ('legacy','node-existing',NULL,'Existing finite job','pending',2.0,NULL,NULL,NULL,'before','before')''')
        original = dict(connection.execute('SELECT * FROM orchestration_nodes').fetchone())
    store = OrchestrationStore(tmp_path)
    with store._connect() as connection:
        migrated = dict(connection.execute('SELECT * FROM orchestration_nodes').fetchone())
        assert connection.execute('PRAGMA user_version').fetchone()[0] == 6
    assert migrated.pop('completion_mode') == 'natural'
    assert migrated == original
    assert store.get_plan('legacy').revision == 9


def test_control_authority_migration_keeps_legacy_pending_text(tmp_path):
    from swaag.history import _HISTORY_INDEX_MIGRATIONS
    sessions = tmp_path / 'sessions'
    sessions.mkdir()
    path = sessions / 'history.sqlite3'
    exact = '\n  Keep this legacy restriction unchanged.  \n'
    with sqlite3.connect(path) as connection:
        apply_sqlite_migrations(connection,store_name='history',migrations=_HISTORY_INDEX_MIGRATIONS[:1])
        connection.execute('INSERT INTO control_messages(control_id,session_id,message,source,created_at) VALUES (?,?,?,?,?)',
                           ('legacy_control','legacy_session',exact,'cli','2026-10-14T00:00:00Z'))
    store = HistoryStore(sessions)
    pending = store.list_pending_control_messages('legacy_session')
    assert pending[0]['message'] == exact and pending[0]['authority'] == []
    assert _version(path) == 3
