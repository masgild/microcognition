import json
import sqlite3
from contextlib import closing
from pathlib import Path

from backend.schemas.messages import Conversation, DatasetJob


class Memory:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS conversations (id TEXT PRIMARY KEY, state TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS dataset_jobs (job_id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, state TEXT NOT NULL, updated_at REAL NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS document_cache (doc_hash TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at REAL NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS email_knowledge (conversation_id TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at REAL NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS email_drafts (draft_id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, payload TEXT NOT NULL, updated_at REAL NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS email_ledger (conversation_id TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at REAL NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS chat_knowledge (conversation_id TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at REAL NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS chat_ledger (conversation_id TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at REAL NOT NULL)"
            )

    def connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def read(self, key):
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT state FROM conversations WHERE id=?", (str(key),)
            ).fetchone()
        return Conversation.model_validate_json(row[0]) if row else Conversation()

    def save(self, key, state):
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO conversations VALUES (?,?)",
                (str(key), state.model_dump_json()),
            )

    def clear(self, key):
        with closing(self.connect()) as db, db:
            db.execute("DELETE FROM conversations WHERE id=?", (str(key),))
            db.execute("DELETE FROM chat_knowledge WHERE conversation_id=?", (str(key),))
            db.execute("DELETE FROM chat_ledger WHERE conversation_id=?", (str(key),))

    def save_job(self, job: DatasetJob) -> DatasetJob:
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO dataset_jobs (job_id, conversation_id, state, updated_at) VALUES (?,?,?,?)",
                (job.job_id, str(job.conversation_id), job.model_dump_json(), job.updated_at),
            )
        return job

    def get_job(self, job_id: str) -> DatasetJob | None:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT state FROM dataset_jobs WHERE job_id=?", (job_id,)
            ).fetchone()
        return DatasetJob.model_validate_json(row[0]) if row else None

    def get_latest_job(self, conversation_id) -> DatasetJob | None:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT state FROM dataset_jobs WHERE conversation_id=? ORDER BY updated_at DESC LIMIT 1",
                (str(conversation_id),),
            ).fetchone()
        return DatasetJob.model_validate_json(row[0]) if row else None

    def delete_job(self, job_id: str):
        with closing(self.connect()) as db, db:
            db.execute("DELETE FROM dataset_jobs WHERE job_id=?", (job_id,))

    def get_document_cache(self, doc_hash: str) -> dict | None:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT payload FROM document_cache WHERE doc_hash=?", (doc_hash,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save_document_cache(self, doc_hash: str, payload: dict, updated_at: float):
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO document_cache (doc_hash, payload, updated_at) VALUES (?,?,?)",
                (doc_hash, json.dumps(payload), updated_at),
            )

    def get_email_knowledge(self, conversation_id) -> dict | None:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT payload FROM email_knowledge WHERE conversation_id=?",
                (str(conversation_id),),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save_email_knowledge(self, conversation_id, payload: dict, updated_at: float):
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO email_knowledge (conversation_id, payload, updated_at) VALUES (?,?,?)",
                (str(conversation_id), json.dumps(payload), updated_at),
            )

    def save_email_draft(self, draft_id: str, conversation_id, payload: dict, updated_at: float):
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO email_drafts (draft_id, conversation_id, payload, updated_at) VALUES (?,?,?,?)",
                (draft_id, str(conversation_id), json.dumps(payload), updated_at),
            )

    def get_email_draft(self, draft_id: str) -> dict | None:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT payload FROM email_drafts WHERE draft_id=?", (draft_id,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def list_email_drafts(self, conversation_id) -> list[dict]:
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT payload FROM email_drafts WHERE conversation_id=? ORDER BY updated_at DESC",
                (str(conversation_id),),
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def get_email_ledger(self, conversation_id) -> dict | None:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT payload FROM email_ledger WHERE conversation_id=?",
                (str(conversation_id),),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save_email_ledger(self, conversation_id, payload: dict, updated_at: float):
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO email_ledger (conversation_id, payload, updated_at) VALUES (?,?,?)",
                (str(conversation_id), json.dumps(payload), updated_at),
            )

    def get_chat_knowledge(self, conversation_id) -> dict | None:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT payload FROM chat_knowledge WHERE conversation_id=?",
                (str(conversation_id),),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save_chat_knowledge(self, conversation_id, payload: dict, updated_at: float):
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO chat_knowledge (conversation_id, payload, updated_at) VALUES (?,?,?)",
                (str(conversation_id), json.dumps(payload), updated_at),
            )

    def delete_chat_knowledge(self, conversation_id):
        with closing(self.connect()) as db, db:
            db.execute(
                "DELETE FROM chat_knowledge WHERE conversation_id=?",
                (str(conversation_id),),
            )

    def get_chat_ledger(self, conversation_id) -> dict | None:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT payload FROM chat_ledger WHERE conversation_id=?",
                (str(conversation_id),),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save_chat_ledger(self, conversation_id, payload: dict, updated_at: float):
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO chat_ledger (conversation_id, payload, updated_at) VALUES (?,?,?)",
                (str(conversation_id), json.dumps(payload), updated_at),
            )
