import contextlib
import io
import os
import sqlite3
from datetime import datetime

import faiss
import numpy as np
from .config import MEMORY_DIR, FAISS_INDEX_PATH, SQLITE_DB_PATH, EMBEDDING_MODEL, DEFAULT_RECALL_K, SEMANTIC_DEDUP_THRESHOLD

class Memory:
    def __init__(self):
        if not os.path.exists(MEMORY_DIR):
            os.makedirs(MEMORY_DIR)

        self.conn = sqlite3.connect(SQLITE_DB_PATH)
        self.cursor = self.conn.cursor()
        self._create_table()

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            from sentence_transformers import SentenceTransformer
            self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        embedding_dim = self.embedding_model.get_sentence_embedding_dimension()

        self._embedding_dim = embedding_dim
        self.index = faiss.IndexIDMap(faiss.IndexFlatL2(embedding_dim))
        self._rebuild_index()  # always rebuild from SQLite to fix any duplicates/drift

    def _rebuild_index(self) -> None:
        """Reconstruct the FAISS index from embeddings stored in SQLite.
        Uses the saved BLOB — no re-encoding needed. Eliminates duplicates."""
        self.index = faiss.IndexIDMap(faiss.IndexFlatL2(self._embedding_dim))
        rows = self.cursor.execute(
            "SELECT id, embed FROM notes WHERE embed IS NOT NULL ORDER BY id"
        ).fetchall()
        if rows:
            ids = np.array([r[0] for r in rows], dtype=np.int64)
            vecs = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
            self.index.add_with_ids(vecs, ids)
        faiss.write_index(self.index, FAISS_INDEX_PATH)

    def _create_table(self):
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS notes(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts DATETIME DEFAULT CURRENT_TIMESTAMP,
                text TEXT,
                embed BLOB
            );
        """)
        self.conn.commit()

    def save_note(self, text: str) -> int:
        """Save a note. Returns note_id on success, -1 if rejected as duplicate."""
        text = text.strip()

        # 1. Exact duplicate check
        self.cursor.execute("SELECT id FROM notes WHERE text = ?", (text,))
        if self.cursor.fetchone():
            return -1

        embedding = self.embedding_model.encode([text])[0].astype(np.float32)

        # 2. Semantic duplicate check — reject if too close to an existing note
        if self.index.ntotal > 0:
            distances, _ = self.index.search(embedding.reshape(1, -1), k=1)
            if distances[0][0] < SEMANTIC_DEDUP_THRESHOLD:
                return -1

        embed_blob = embedding.tobytes()
        self.cursor.execute("INSERT INTO notes (text, embed) VALUES (?, ?)", (text, embed_blob))
        self.conn.commit()
        note_id = self.cursor.lastrowid
        if note_id is None:
            return -1

        self.index.add_with_ids(embedding.reshape(1, -1), np.array([note_id], dtype=np.int64))
        faiss.write_index(self.index, FAISS_INDEX_PATH)
        return note_id

    def recall(self, query: str, k: int = DEFAULT_RECALL_K) -> list[str]:
        if self.index.ntotal == 0:
            return ["No notes available to recall."]

        query_embedding = self.embedding_model.encode([query])[0].astype(np.float32).reshape(1, -1)
        distances, ids = self.index.search(query_embedding, k=min(k, self.index.ntotal))

        recalled_notes = []
        for note_id in ids[0]:
            if note_id != -1: # FAISS can return -1 if fewer than k results found
                self.cursor.execute("SELECT text FROM notes WHERE id = ?", (int(note_id),))
                result = self.cursor.fetchone()
                if result:
                    recalled_notes.append(result[0])
        return recalled_notes if recalled_notes else ["No relevant notes found."]

    def get_all_notes_for_summary(self, limit=200): # Arbitrary limit for summarization
        """Fetches recent notes, could be used as input for context summarization."""
        self.cursor.execute("SELECT text FROM notes ORDER BY ts DESC LIMIT ?", (limit,))
        return [row[0] for row in self.cursor.fetchall()]

    def clear(self) -> None:
        """Delete all notes from SQLite and reset the FAISS index."""
        self.cursor.execute("DELETE FROM notes")
        self.conn.commit()
        self.index = faiss.IndexIDMap(faiss.IndexFlatL2(self._embedding_dim))
        faiss.write_index(self.index, FAISS_INDEX_PATH)

    def close(self):
        self.conn.close()