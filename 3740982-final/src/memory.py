"""SQLite-backed LangGraph checkpoints using the SDK's checkpoint serializer."""
import sqlite3
from contextlib import ExitStack
from pathlib import Path
from threading import RLock

from langgraph.checkpoint.memory import InMemorySaver


class SqliteThreadCheckpointer(InMemorySaver):
    """Persist per-thread serialized checkpoint stores atomically after every write.

    A single process owns a saver. Each transaction stores only the affected thread.
    The LangGraph serializer handles checkpoint and message types.
    """

    fields = ("storage", "writes", "blobs", "transcripts", "transcript_entries")

    def __init__(self, path):
        super().__init__()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, check_same_thread=False)
        self.lock = RLock()
        self.connection.execute("CREATE TABLE IF NOT EXISTS checkpoints (thread_id TEXT PRIMARY KEY, kind TEXT, data BLOB)")
        for thread_id, kind, data in self.connection.execute("SELECT thread_id, kind, data FROM checkpoints"):
            snapshot = self.serde.loads_typed((kind, data))
            self.storage[thread_id].update(snapshot["storage"])
            for field in self.fields[1:]:
                getattr(self, field).update(snapshot[field])

    def _save(self, thread_id):
        snapshot = {"storage": dict(self.storage.get(thread_id, {}))}
        for field in self.fields[1:]:
            snapshot[field] = {key: value for key, value in getattr(self, field).items() if key[0] == thread_id}
        kind, data = self.serde.dumps_typed(snapshot)
        with self.connection:
            self.connection.execute("INSERT OR REPLACE INTO checkpoints VALUES (?,?,?)", (thread_id, kind, data))

    def put(self, config, checkpoint, metadata, new_versions):
        with self.lock:
            result = super().put(config, checkpoint, metadata, new_versions)
            self._save(config["configurable"]["thread_id"])
            return result

    def put_writes(self, config, writes, task_id, task_path=""):
        with self.lock:
            super().put_writes(config, writes, task_id, task_path)
            self._save(config["configurable"]["thread_id"])

    def get_tuple(self, config):
        with self.lock:
            return super().get_tuple(config)

    def list(self, config, **kwargs):
        with self.lock:
            return iter(list(super().list(config, **kwargs)))

    def delete_thread(self, thread_id):
        with self.lock, self.connection:
            super().delete_thread(thread_id)
            self.connection.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))

    def close(self):
        self.connection.close()


class PersistentMemoryManager:
    def __init__(self, settings):
        self.settings = settings
        self.stack = ExitStack()

    def __enter__(self):
        backend = self.settings.checkpointer_backend
        if backend == "memory":
            return InMemorySaver()
        if backend == "sqlite":
            saver = SqliteThreadCheckpointer(self.settings.sqlite_db_path)
            self.stack.callback(saver.close)
            return saver
        if backend == "postgres":
            from langgraph.checkpoint.postgres import PostgresSaver
            saver = self.stack.enter_context(PostgresSaver.from_conn_string(self.settings.postgres_dsn))
            saver.setup()
            return saver
        raise ValueError(f"Unknown checkpoint backend {backend}")

    def __exit__(self, *args):
        self.stack.__exit__(*args)
