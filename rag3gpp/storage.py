from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import struct
from collections import Counter, defaultdict
from pathlib import Path

from .indexing import Embedder, HashingEmbedder, load_chunks
from .models import Chunk
from .text import cosine, tokenize


SCHEMA_VERSION = "2"
BUILD_ORDER = "length-v1"
MAX_EMBEDDING_TEXT_CHARS = 8_000


def _embedding_text(chunk: Chunk) -> str:
    # The pinned BGE model truncates at 512 tokens. Bounding the input well
    # beyond that context prevents tokenizers from scanning huge tables/code
    # whose tail could never affect the embedding.
    return f"{chunk.section_title}\n{chunk.text}\n{' '.join(chunk.acronym_expansions.values())}"[:MAX_EMBEDDING_TEXT_CHARS]


def corpus_fingerprint(chunks: list[Chunk]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        indexed_record = {
            "id": chunk.id,
            "source_sha256": chunk.source_sha256,
            "spec_number": chunk.spec_number,
            "release": chunk.release,
            "clause": chunk.clause,
            "section_title": chunk.section_title,
            "text": chunk.text,
            "acronym_expansions": sorted(chunk.acronym_expansions.items()),
        }
        digest.update(json.dumps(indexed_record, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _pack(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _unpack(payload: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(payload) // 4}f", payload))


class PersistentIndexStore:
    """Versioned SQLite persistence for dense vectors and BM25 postings."""
    def __init__(self, path: Path):
        self.path = path

    def build(self, chunks: list[Chunk], embedder: Embedder, batch_size: int = 1_024, max_batches: int | None = None, rebuild: bool = False) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        try:
            expected_embedder = str(getattr(embedder, "identity", type(embedder).__name__))
            expected_fingerprint = corpus_fingerprint(chunks)
            has_metadata = connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'").fetchone()
            existing = dict(connection.execute("SELECT key, value FROM metadata")) if has_metadata else {}
            resumable = existing.get("build_status") == "building" and not rebuild
            if resumable and (existing.get("corpus_fingerprint") != expected_fingerprint or existing.get("embedder") != expected_embedder):
                raise RuntimeError("Incomplete index belongs to a different corpus or embedding model")
            if resumable and existing.get("build_order") != BUILD_ORDER:
                raise RuntimeError("Incomplete index uses an incompatible build order; restart with --rebuild")
            if existing.get("build_status") == "complete" and existing.get("corpus_fingerprint") == expected_fingerprint and existing.get("embedder") == expected_embedder:
                return
            if not resumable:
                connection.executescript("""
                    PRAGMA journal_mode=WAL;
                    DROP TABLE IF EXISTS metadata; DROP TABLE IF EXISTS documents;
                    DROP TABLE IF EXISTS dense_vectors; DROP TABLE IF EXISTS postings;
                    CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                    CREATE TABLE documents (idx INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE NOT NULL, token_count INTEGER NOT NULL);
                    CREATE TABLE dense_vectors (idx INTEGER PRIMARY KEY, vector BLOB NOT NULL);
                    CREATE TABLE postings (term TEXT NOT NULL, idx INTEGER NOT NULL, tf INTEGER NOT NULL, PRIMARY KEY(term, idx));
                    CREATE INDEX postings_term_idx ON postings(term);
                """)
                initial = {
                    "schema_version": SCHEMA_VERSION,
                    "corpus_fingerprint": expected_fingerprint,
                    "document_count": str(len(chunks)),
                    "average_length": "0",
                    "embedder": expected_embedder,
                    "build_status": "building",
                    "completed_documents": "0",
                    "build_order": BUILD_ORDER,
                }
                connection.executemany("INSERT INTO metadata VALUES (?, ?)", initial.items())
                connection.commit()
            def indexed_length(index: int) -> int:
                chunk = chunks[index]
                return len(chunk.section_title) + len(chunk.text) + sum(map(len, chunk.acronym_expansions.values()))
            order = sorted(range(len(chunks)), key=lambda index: (indexed_length(index), index))
            start_position = int(dict(connection.execute("SELECT key, value FROM metadata")).get("completed_documents", "0"))
            batches_done = 0
            for start in range(start_position, len(order), batch_size):
                batch_indices = order[start:start + batch_size]
                batch = [chunks[index] for index in batch_indices]
                texts = [_embedding_text(chunk) for chunk in batch]
                vectors = embedder.embed(texts)
                if len(vectors) != len(batch):
                    raise RuntimeError("Embedding provider returned an incomplete batch")
                for index, chunk, text, vector in zip(batch_indices, batch, texts, vectors):
                    terms = tokenize(text)
                    connection.execute("INSERT INTO documents VALUES (?, ?, ?)", (index, chunk.id, len(terms)))
                    connection.execute("INSERT INTO dense_vectors VALUES (?, ?)", (index, _pack(vector)))
                    connection.executemany("INSERT INTO postings VALUES (?, ?, ?)", ((term, index, frequency) for term, frequency in Counter(terms).items()))
                connection.execute("UPDATE metadata SET value=? WHERE key='completed_documents'", (str(start + len(batch)),))
                connection.commit()
                batches_done += 1
                if max_batches is not None and batches_done >= max_batches:
                    return
            average = connection.execute("SELECT AVG(token_count) FROM documents").fetchone()[0] or 0.0
            connection.execute("UPDATE metadata SET value=? WHERE key='average_length'", (str(average),))
            connection.execute("UPDATE metadata SET value='complete' WHERE key='build_status'")
            connection.commit()
        finally:
            connection.close()

    def extend_from(
        self,
        base_path: Path,
        base_chunks: list[Chunk],
        extra_chunks: list[Chunk],
        embedder: Embedder,
    ) -> None:
        """Create a new valid index by appending a small evidence sidecar.

        The base index is never mutated. SQLite's backup API produces a
        consistent copy, then the new vectors/postings and combined corpus
        fingerprint are committed atomically.
        """
        if not extra_chunks:
            raise ValueError("extra_chunks must not be empty")
        if self.path.resolve() == base_path.resolve():
            raise ValueError("extended index path must differ from the base index")
        if self.path.exists():
            raise FileExistsError(f"extended index already exists: {self.path}")
        if len({chunk.id for chunk in base_chunks + extra_chunks}) != len(base_chunks) + len(extra_chunks):
            raise ValueError("base and extra chunks contain duplicate IDs")
        base_store = PersistentIndexStore(base_path)
        base_store.validate(base_chunks)
        expected_embedder = str(getattr(embedder, "identity", type(embedder).__name__))
        if base_store.metadata().get("embedder") != expected_embedder:
            raise RuntimeError("Base index was built with a different embedding model")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        source = sqlite3.connect(base_path)
        target = sqlite3.connect(self.path)
        try:
            source.backup(target)
            target.execute("BEGIN IMMEDIATE")
            for offset, chunk in enumerate(extra_chunks):
                index = len(base_chunks) + offset
                text = _embedding_text(chunk)
                terms = tokenize(text)
                vector = embedder.embed([text])[0]
                target.execute("INSERT INTO documents VALUES (?, ?, ?)", (index, chunk.id, len(terms)))
                target.execute("INSERT INTO dense_vectors VALUES (?, ?)", (index, _pack(vector)))
                target.executemany(
                    "INSERT INTO postings VALUES (?, ?, ?)",
                    ((term, index, frequency) for term, frequency in Counter(terms).items()),
                )
            combined = base_chunks + extra_chunks
            average = target.execute("SELECT AVG(token_count) FROM documents").fetchone()[0] or 0.0
            updates = {
                "corpus_fingerprint": corpus_fingerprint(combined),
                "document_count": str(len(combined)),
                "completed_documents": str(len(combined)),
                "average_length": str(average),
                "build_status": "complete",
            }
            target.executemany("UPDATE metadata SET value=? WHERE key=?", ((value, key) for key, value in updates.items()))
            target.commit()
        except Exception:
            target.rollback()
            target.close()
            source.close()
            self.path.unlink(missing_ok=True)
            raise
        finally:
            if source:
                source.close()
            if target:
                target.close()
        self.validate(base_chunks + extra_chunks)

    def metadata(self) -> dict[str, str]:
        connection = sqlite3.connect(self.path)
        try:
            return dict(connection.execute("SELECT key, value FROM metadata"))
        finally:
            connection.close()

    def validate(self, chunks: list[Chunk]) -> None:
        metadata = self.metadata()
        if metadata.get("schema_version") != SCHEMA_VERSION:
            raise RuntimeError("Persistent index schema is incompatible; rebuild the index")
        if metadata.get("corpus_fingerprint") != corpus_fingerprint(chunks):
            raise RuntimeError("Persistent index does not match the supplied chunk corpus")
        if metadata.get("build_status") != "complete":
            raise RuntimeError("Persistent index build is incomplete; resume the build before serving")


class SQLiteDenseIndex:
    def __init__(self, path: Path, chunks: list[Chunk], embedder: Embedder):
        self.path, self.chunks, self.embedder = path, chunks, embedder
        store = PersistentIndexStore(path)
        store.validate(chunks)
        expected = str(getattr(embedder, "identity", type(embedder).__name__))
        if store.metadata().get("embedder") != expected:
            raise RuntimeError("Persistent dense index was built with a different embedding model")
        self._matrix = self._indices = self._numpy = None
        try:
            import numpy as np
            connection = sqlite3.connect(self.path)
            try:
                rows = list(connection.execute("SELECT idx, vector FROM dense_vectors ORDER BY idx"))
            finally:
                connection.close()
            if rows:
                self._numpy = np
                self._indices = np.asarray([index for index, _ in rows], dtype=np.int64)
                self._matrix = np.vstack([np.frombuffer(payload, dtype="<f4") for _, payload in rows])
        except ImportError:
            pass

    def search(self, query: str, allowed: set[int] | None = None, top_k: int = 20) -> list[tuple[int, float]]:
        query_vector = self.embedder.embed([query])[0]
        if self._matrix is not None and self._indices is not None and self._numpy is not None:
            np = self._numpy
            positions = np.arange(len(self._indices)) if allowed is None else np.asarray(
                [position for position, index in enumerate(self._indices) if int(index) in allowed], dtype=np.int64
            )
            if not len(positions):
                return []
            scores = self._matrix[positions] @ np.asarray(query_vector, dtype=np.float32)
            count = min(top_k, len(scores))
            selected = np.argpartition(scores, -count)[-count:]
            pairs = [(int(self._indices[positions[position]]), float(scores[position])) for position in selected]
            return sorted(pairs, key=lambda pair: (-pair[1], pair[0]))
        connection = sqlite3.connect(self.path)
        try:
            rows = connection.execute("SELECT idx, vector FROM dense_vectors")
            scores = [(index, cosine(query_vector, _unpack(payload))) for index, payload in rows if allowed is None or index in allowed]
        finally:
            connection.close()
        return sorted(scores, key=lambda pair: (-pair[1], pair[0]))[:top_k]


class SQLiteBM25Index:
    def __init__(self, path: Path, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.path, self.chunks, self.k1, self.b = path, chunks, k1, b
        store = PersistentIndexStore(path)
        store.validate(chunks)
        metadata = store.metadata()
        self.total, self.average_length = int(metadata["document_count"]), float(metadata["average_length"])
        connection = sqlite3.connect(self.path)
        try:
            self.lengths = dict(connection.execute("SELECT idx, token_count FROM documents"))
        finally:
            connection.close()

    def search(self, query: str, allowed: set[int] | None = None, top_k: int = 20) -> list[tuple[int, float]]:
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms:
            return []
        placeholders = ",".join("?" for _ in terms)
        connection = sqlite3.connect(self.path)
        try:
            rows = list(connection.execute(f"SELECT term, idx, tf FROM postings WHERE term IN ({placeholders})", terms))
        finally:
            connection.close()
        document_frequency = Counter(term for term, _, _ in rows)
        scores: dict[int, float] = defaultdict(float)
        for term, index, frequency in rows:
            if allowed is not None and index not in allowed:
                continue
            df = document_frequency[term]
            idf = math.log(1 + (self.total - df + 0.5) / (df + 0.5))
            ratio = self.lengths[index] / max(self.average_length, 1)
            scores[index] += idf * frequency * (self.k1 + 1) / (frequency + self.k1 * (1 - self.b + self.b * ratio))
        return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a versioned persistent hybrid retrieval index")
    parser.add_argument("chunks", type=Path)
    parser.add_argument("database", type=Path)
    parser.add_argument("--dense-model", help="Sentence-transformers model path or ID; omit only for offline smoke tests")
    parser.add_argument("--dense-revision", help="Immutable model revision")
    parser.add_argument("--rebuild", action="store_true", help="Explicitly replace an existing or stale incomplete index")
    parser.add_argument("--extra-chunks", type=Path, help="Small provenance-locked sidecar to append to the base corpus")
    parser.add_argument("--extend-from", type=Path, help="Completed base index to copy and extend without a full rebuild")
    args = parser.parse_args()
    chunks = load_chunks(args.chunks)
    if args.dense_model:
        from .providers import SentenceTransformerEmbedder
        embedder: Embedder = SentenceTransformerEmbedder(args.dense_model, revision=args.dense_revision)
    else:
        embedder = HashingEmbedder()
    if bool(args.extra_chunks) != bool(args.extend_from):
        parser.error("--extra-chunks and --extend-from must be supplied together")
    if args.extra_chunks:
        extras = load_chunks(args.extra_chunks)
        PersistentIndexStore(args.database).extend_from(args.extend_from, chunks, extras, embedder)
    else:
        PersistentIndexStore(args.database).build(chunks, embedder, rebuild=args.rebuild)
    print(json.dumps(PersistentIndexStore(args.database).metadata(), indent=2))


if __name__ == "__main__":
    main()
