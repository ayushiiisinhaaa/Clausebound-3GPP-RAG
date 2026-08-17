import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from rag3gpp.indexing import HashingEmbedder
from rag3gpp.models import Chunk
from rag3gpp.storage import MAX_EMBEDDING_TEXT_CHARS, PersistentIndexStore, SQLiteBM25Index, SQLiteDenseIndex


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            Chunk("a", "The AMF handles Registration Request.", "23.501", "Architecture", 18, "18.1.0", "5.1", "Registration", None),
            Chunk("b", "The SMF manages PDU sessions.", "23.501", "Architecture", 18, "18.1.0", "5.2", "Sessions", None),
        ]

    def test_persisted_dense_and_sparse_indexes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.sqlite3"
            embedder = HashingEmbedder(64)
            PersistentIndexStore(path).build(self.chunks, embedder, batch_size=1)
            self.assertEqual(SQLiteDenseIndex(path, self.chunks, embedder).search("AMF Registration", top_k=1)[0][0], 0)
            self.assertEqual(SQLiteBM25Index(path, self.chunks).search("Registration Request", top_k=1)[0][0], 0)
            self.assertEqual(PersistentIndexStore(path).metadata()["document_count"], "2")
            dense = SQLiteDenseIndex(path, self.chunks, embedder)
            self.assertEqual(dense.search("AMF Registration", allowed={0}, top_k=5)[0][0], 0)
            self.assertEqual(dense.search("AMF Registration", allowed=set(), top_k=5), [])

    def test_corpus_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.sqlite3"
            PersistentIndexStore(path).build(self.chunks, HashingEmbedder(32))
            with self.assertRaises(RuntimeError):
                PersistentIndexStore(path).validate(self.chunks[:1])

    def test_index_extension_copies_base_and_indexes_sidecar(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder) / "base.sqlite3"
            extended = Path(folder) / "extended.sqlite3"
            embedder = HashingEmbedder(64)
            extra = Chunk("diagram", "N1 connects the UE and AMF.", "23.501", "Architecture", 18, "18.1.0", "4.2.3", "Verified diagram transcription", None)
            PersistentIndexStore(base).build(self.chunks, embedder)
            PersistentIndexStore(extended).extend_from(base, self.chunks, [extra], embedder)
            combined = self.chunks + [extra]
            PersistentIndexStore(extended).validate(combined)
            self.assertEqual(PersistentIndexStore(base).metadata()["document_count"], "2")
            self.assertEqual(PersistentIndexStore(extended).metadata()["document_count"], "3")
            self.assertEqual(SQLiteBM25Index(extended, combined).search("N1 UE AMF", top_k=1)[0][0], 2)
            self.assertEqual(SQLiteDenseIndex(extended, combined, embedder).search("N1 UE AMF", allowed={2}, top_k=1)[0][0], 2)

    def test_acronym_expansion_change_invalidates_stale_index(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.sqlite3"
            PersistentIndexStore(path).build(self.chunks, HashingEmbedder(32))
            corrected = [
                replace(self.chunks[0], acronym_expansions={"5G VN": "5G Virtual Network"}),
                self.chunks[1],
            ]
            with self.assertRaises(RuntimeError):
                PersistentIndexStore(path).validate(corrected)

    def test_embedding_model_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.sqlite3"
            PersistentIndexStore(path).build(self.chunks, HashingEmbedder(32))
            with self.assertRaises(RuntimeError):
                SQLiteDenseIndex(path, self.chunks, HashingEmbedder(64))

    def test_interrupted_build_resumes_and_fails_closed_until_complete(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.sqlite3"
            store = PersistentIndexStore(path)
            store.build(self.chunks, HashingEmbedder(32), batch_size=1, max_batches=1)
            self.assertEqual(store.metadata()["completed_documents"], "1")
            with self.assertRaises(RuntimeError):
                store.validate(self.chunks)
            store.build(self.chunks, HashingEmbedder(32), batch_size=1)
            self.assertEqual(store.metadata()["build_status"], "complete")
            store.validate(self.chunks)

    def test_explicit_rebuild_replaces_mismatched_incomplete_index(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.sqlite3"
            store = PersistentIndexStore(path)
            store.build(self.chunks, HashingEmbedder(32), batch_size=1, max_batches=1)
            changed = [replace(self.chunks[0], text="Corrected AMF evidence."), self.chunks[1]]
            with self.assertRaises(RuntimeError):
                store.build(changed, HashingEmbedder(32))
            store.build(changed, HashingEmbedder(32), rebuild=True)
            store.validate(changed)

    def test_length_bucketing_restores_original_vector_order(self):
        class LengthEmbedder:
            identity = "length"
            def embed(self, texts): return [[float(len(text))] for text in texts]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.sqlite3"
            chunks = [replace(self.chunks[0], text="long evidence paragraph"), replace(self.chunks[1], text="short")]
            PersistentIndexStore(path).build(chunks, LengthEmbedder(), batch_size=2)
            import sqlite3, struct
            connection = sqlite3.connect(path)
            try:
                values = [struct.unpack("<f", payload)[0] for _, payload in connection.execute("SELECT idx, vector FROM dense_vectors ORDER BY idx")]
            finally:
                connection.close()
            expected = [float(len(f"{chunk.section_title}\n{chunk.text}\n")) for chunk in chunks]
            self.assertEqual(values, expected)
            self.assertEqual(PersistentIndexStore(path).metadata()["build_order"], "length-v1")

    def test_embedding_input_is_bounded_but_sparse_text_is_complete(self):
        class CapturingEmbedder:
            identity = "capturing"
            seen = []
            def embed(self, texts):
                self.seen.extend(texts)
                return [[1.0] for _ in texts]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.sqlite3"
            long_chunk = replace(self.chunks[0], text="registration " * 2_000 + "tail-marker")
            embedder = CapturingEmbedder()
            PersistentIndexStore(path).build([long_chunk], embedder)
            self.assertEqual(len(embedder.seen[0]), MAX_EMBEDDING_TEXT_CHARS)
            self.assertIn("tail-marker", long_chunk.text)


if __name__ == "__main__":
    unittest.main()
