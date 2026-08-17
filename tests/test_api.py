import unittest
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from rag3gpp.api import ChatService, RateLimiter, make_handler
from rag3gpp.models import Answer, Chunk, ClaimVerdict
from rag3gpp.pipeline import RAGPipeline


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.chunk = Chunk("source-1", "The AMF handles the Registration Request from the UE.", "23.501", "Architecture", 18, "18.1.0", "5.1", "Registration", None)
        self.service = ChatService(RAGPipeline([self.chunk]))

    def test_chat_contract(self):
        result = self.service.chat({"query": "What handles Registration Request?", "release": "18"})
        self.assertFalse(result["refused"])
        self.assertEqual(result["sources"][0]["id"], "source-1")
        self.assertEqual(result["source_count"], 1)
        self.assertEqual(result["evidence_passage_count"], 1)

    def test_refusal_never_exposes_discarded_candidate_claims(self):
        class RefusingPipeline:
            chunks = [self.chunk]

            def answer(inner_self, *args, **kwargs):
                verdict = ClaimVerdict(
                    "Figure 4.2.3-1 depicts the architecture.",
                    [self.chunk.citation], True, 1.0, "verbatim", [self.chunk.id],
                )
                return Answer(
                    "Insufficient grounding in the available 3GPP specifications to answer this question.",
                    True,
                    "broad architecture evidence lacks indexed diagram topology",
                    verdicts=[verdict],
                )

        result = ChatService(RefusingPipeline()).chat({"query": "Non-roaming architecture"})
        self.assertTrue(result["refused"])
        self.assertEqual(result["claims"], [])
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["source_count"], 0)
        self.assertEqual(result["evidence_passage_count"], 0)

    def test_source_contract_and_input_validation(self):
        self.assertEqual(self.service.source("source-1")["clause"], "5.1")
        with self.assertRaisesRegex(ValueError, "query is required"):
            self.service.chat({"query": ""})
        self.assertEqual(self.service.health()["status"], "ok")
        self.assertEqual(self.service.health()["mode"], "offline")
        self.assertEqual(self.service.health()["documents"], 1)
        self.assertEqual(self.service.health()["element_types"], {"text": 1})

    def test_health_reports_release_coverage_gaps(self):
        chunks = [
            self.chunk,
            Chunk("ngap", "NGAP evidence.", "38.413", "NGAP", 17, "17.1.0", "5", "Procedure", None),
        ]
        health = ChatService(RAGPipeline(chunks)).health()
        self.assertEqual(health["coverage_gaps"], {"23.501": [17], "38.413": [18]})

    def test_strict_payload_types_conflicts_and_public_metadata(self):
        invalid = [
            [], "question", {"query": None}, {"query": {}},
            {"query": "test", "release": True}, {"query": "test", "release": 18.0},
            {"query": "test", "spec_number": None, "release": 19},
            {"query": "TS 23.501 test", "spec_number": "38.331"},
        ]
        for payload in invalid:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                self.service.chat(payload)
        result = self.service.chat({"query": "What handles Registration Request?", "spec_number": "TS23501"})
        self.assertNotIn("source_path", result["sources"][0])
        self.assertNotIn("archive_url", result["sources"][0])
        self.assertNotIn("diagnostics", result)
        self.assertNotIn("verdicts", result)
        self.assertEqual(result["claims"][0]["source_ids"], ["source-1"])

    def test_http_rejects_non_object_json_without_dropping_connection(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.service))
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/api/chat"
            for payload in ([], "question", {"query": None}):
                request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
                with self.assertRaises(urllib.error.HTTPError) as rejected:
                    urllib.request.urlopen(request)
                self.assertEqual(rejected.exception.code, 400)
        finally:
            server.shutdown(); server.server_close(); thread.join()

    def test_rate_limiter(self):
        limiter = RateLimiter(1)
        self.assertTrue(limiter.allow("client"))
        self.assertFalse(limiter.allow("client"))
        with self.assertRaises(ValueError):
            make_handler(self.service, max_concurrent_requests=0)

    def test_bearer_access_control(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.service, "secret"))
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        url = f"http://127.0.0.1:{server.server_port}/api/chat"
        payload = json.dumps({"query": "What handles Registration Request?", "release": 18}).encode()
        try:
            with self.assertRaises(urllib.error.HTTPError) as rejected:
                urllib.request.urlopen(urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}))
            self.assertEqual(rejected.exception.code, 401)
            request = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json", "Authorization": "Bearer secret"})
            with urllib.request.urlopen(request) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
        finally:
            server.shutdown(); server.server_close(); thread.join()

    def test_concurrency_capacity_returns_503_instead_of_queueing(self):
        started = threading.Event(); release = threading.Event()
        class BlockingService:
            def chat(self, payload):
                started.set(); release.wait(5)
                return {"text": "done", "refused": False, "sources": [], "claims": []}
            def health(self): return {"status": "ok"}
            def source(self, chunk_id): return None
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(BlockingService(), max_concurrent_requests=1))
        server_thread = threading.Thread(target=server.serve_forever, daemon=True); server_thread.start()
        first_result = []
        url = f"http://127.0.0.1:{server.server_port}/api/chat"
        request = lambda: urllib.request.Request(url, data=b'{"query":"test"}', headers={"Content-Type": "application/json"})
        first = threading.Thread(target=lambda: first_result.append(urllib.request.urlopen(request()).status), daemon=True); first.start()
        try:
            self.assertTrue(started.wait(2))
            with self.assertRaises(urllib.error.HTTPError) as rejected:
                urllib.request.urlopen(request())
            self.assertEqual(rejected.exception.code, 503)
        finally:
            release.set(); first.join(5)
            server.shutdown(); server.server_close(); server_thread.join()
        self.assertEqual(first_result, [200])


if __name__ == "__main__":
    unittest.main()
