from __future__ import annotations

import argparse
import json
import mimetypes
import os
import hmac
import logging
import time
import uuid
from collections import defaultdict, deque
from threading import BoundedSemaphore, Lock
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from .indexing import load_chunks
from .pipeline import RAGPipeline
from .generation import GroundedGenerator, ResponsesAPIGenerator
from .providers import SentenceTransformerEmbedder, SentenceTransformerNLIJudge, SentenceTransformerReranker
from .storage import SQLiteBM25Index, SQLiteDenseIndex
from .verification import GroundednessVerifier

STATIC = Path(__file__).with_name("static")
LOGGER = logging.getLogger("rag3gpp.api")
MAX_QUERY_CHARS = 2_000
SUPPORTED_RELEASES = set(range(15, 19))
SPEC_FILTER_RE = re.compile(r"^(?:TS|TR)?\s*(\d{2})[.\s]?(\d{3})$", re.I)


class RateLimiter:
    def __init__(self, requests_per_minute: int):
        self.limit = requests_per_minute
        self.events: dict[str, deque[float]] = defaultdict(deque)
        self.lock = Lock()
        self.last_cleanup = time.monotonic()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self.lock:
            if now - self.last_cleanup >= 60:
                for candidate in list(self.events):
                    values = self.events[candidate]
                    while values and values[0] < now - 60:
                        values.popleft()
                    if not values:
                        del self.events[candidate]
                self.last_cleanup = now
            events = self.events[key]
            while events and events[0] < now - 60:
                events.popleft()
            if len(events) >= self.limit:
                return False
            events.append(now)
            return True


class ChatService:
    def __init__(self, pipeline: RAGPipeline, mode: str = "offline"):
        self.pipeline = pipeline
        self.mode = mode
        self.by_id = {chunk.id: chunk for chunk in pipeline.chunks}
        self.available_releases = {chunk.release for chunk in pipeline.chunks}
        self.available_specs = {chunk.spec_number for chunk in pipeline.chunks}
        self.available_pairs = {(chunk.spec_number, chunk.release) for chunk in pipeline.chunks}

    @staticmethod
    def _public_source(chunk) -> dict:
        return {
            "id": chunk.id,
            "citation": chunk.citation,
            "text": chunk.text,
            "spec_number": chunk.spec_number,
            "spec_title": chunk.spec_title,
            "release": chunk.release,
            "version": chunk.version,
            "clause": chunk.clause,
            "section_title": chunk.section_title,
            "element_type": chunk.element_type,
            "publication_date": chunk.publication_date,
            "working_group": chunk.working_group,
        }

    def _validate_payload(self, payload: object) -> tuple[str, int | None, str | None]:
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        query_value = payload.get("query")
        if not isinstance(query_value, str):
            raise ValueError("query must be a string")
        query = query_value.strip()
        if not query:
            raise ValueError("query is required")
        if len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"query exceeds {MAX_QUERY_CHARS} characters")

        release_value = payload.get("release")
        if release_value in (None, "", "auto"):
            release = None
        elif isinstance(release_value, bool):
            raise ValueError("release must be an integer from 15 to 18 or 'auto'")
        elif isinstance(release_value, int):
            release = release_value
        elif isinstance(release_value, str) and release_value.isdigit():
            release = int(release_value)
        else:
            raise ValueError("release must be an integer from 15 to 18 or 'auto'")
        if release is not None and release not in self.available_releases:
            raise ValueError(f"release {release} is not available")

        spec_value = payload.get("spec_number")
        if spec_value in (None, ""):
            spec = None
        elif not isinstance(spec_value, str):
            raise ValueError("spec_number must be a string such as '23.501'")
        else:
            match = SPEC_FILTER_RE.fullmatch(spec_value.strip())
            if not match:
                raise ValueError("spec_number must use the form '23.501'")
            spec = f"{match.group(1)}.{match.group(2)}"
            if spec not in self.available_specs:
                raise ValueError(f"specification {spec} is not available")

        query_releases = {int(value) for value in re.findall(r"\brel(?:ease)?[.\- ]*(\d{1,2})\b", query, re.I)}
        unsupported = query_releases - self.available_releases
        if unsupported:
            raise ValueError(f"release {min(unsupported)} is not available")
        if release is not None and query_releases and query_releases != {release}:
            raise ValueError("release filter conflicts with the release stated in the question")
        query_specs = {f"{major}.{minor}" for major, minor in re.findall(r"\b(?:TS|TR)\s*(\d{2})[.\s]?(\d{3})\b", query, re.I)}
        unavailable_specs = query_specs - self.available_specs
        if unavailable_specs:
            raise ValueError(f"specification {sorted(unavailable_specs)[0]} is not available")
        if spec is not None and query_specs and query_specs != {spec}:
            raise ValueError("specification filter conflicts with the specification stated in the question")
        effective_specs = {spec} if spec is not None else query_specs
        effective_releases = {release} if release is not None else query_releases
        if effective_specs and effective_releases:
            unavailable_pairs = [
                (candidate_spec, candidate_release)
                for candidate_spec in effective_specs for candidate_release in effective_releases
                if (candidate_spec, candidate_release) not in self.available_pairs
            ]
            if unavailable_pairs:
                candidate_spec, candidate_release = sorted(unavailable_pairs)[0]
                raise ValueError(f"TS {candidate_spec} Release {candidate_release} is not available")
        return query, release, spec

    def chat(self, payload: dict) -> dict:
        query, release, spec = self._validate_payload(payload)
        answer = self.pipeline.answer(query, release=release, spec_number=spec)
        result = answer.to_dict()
        result["sources"] = [self._public_source(chunk) for chunk in answer.sources]
        result["source_count"] = len({chunk.citation for chunk in answer.sources})
        result["evidence_passage_count"] = len(answer.sources)
        result["claims"] = [
            {
                "text": verdict.claim,
                "citations": verdict.citations,
                "source_ids": list(getattr(verdict, "evidence_chunk_ids", [])),
            }
            for verdict in answer.verdicts if verdict.entailed
        ]
        result.pop("verdicts", None)
        result.pop("diagnostics", None)
        if answer.refused:
            # A verifier may retain entailed candidate verdicts for internal
            # diagnostics even when the final completeness/relevance gate
            # refuses. Never expose those discarded candidates as UI claims.
            result["sources"] = []
            result["source_count"] = 0
            result["evidence_passage_count"] = 0
            result["claims"] = []
            result["reason"] = "insufficient grounding"
        return result

    def source(self, chunk_id: str) -> dict | None:
        chunk = self.by_id.get(chunk_id)
        return self._public_source(chunk) if chunk else None

    def health(self) -> dict:
        expected_releases = (
            set(range(min(self.available_releases), max(self.available_releases) + 1))
            if self.available_releases else set()
        )
        coverage_gaps = {
            spec: sorted(expected_releases - {
                release for candidate, release in self.available_pairs if candidate == spec
            })
            for spec in sorted(self.available_specs)
        }
        coverage_gaps = {spec: releases for spec, releases in coverage_gaps.items() if releases}
        return {
            "status": "ok", "mode": self.mode, "chunks": len(self.pipeline.chunks),
            "documents": len({
                (chunk.spec_number, chunk.release, chunk.version)
                for chunk in self.pipeline.chunks
            }),
            "specifications": sorted(self.available_specs),
            "releases": sorted(self.available_releases),
            "coverage": {
                spec: sorted(release for candidate, release in self.available_pairs if candidate == spec)
                for spec in sorted(self.available_specs)
            },
            "coverage_gaps": coverage_gaps,
            "element_types": {
                kind: sum(chunk.element_type == kind for chunk in self.pipeline.chunks)
                for kind in sorted({chunk.element_type for chunk in self.pipeline.chunks})
            },
        }


def make_handler(service: ChatService, access_token: str = "", requests_per_minute: int = 60, max_concurrent_requests: int = 2):
    if requests_per_minute < 1 or max_concurrent_requests < 1:
        raise ValueError("request and concurrency limits must be positive")
    limiter = RateLimiter(requests_per_minute)
    capacity = BoundedSemaphore(max_concurrent_requests)
    class Handler(BaseHTTPRequestHandler):
        def _headers(self, request_id: str) -> None:
            self.send_header("X-Request-ID", request_id)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'")

        def _json(self, body: dict, status: int = 200, request_id: str = "") -> None:
            value = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._headers(request_id or str(uuid.uuid4()))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(value)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(value)

        def _authorized(self) -> bool:
            if not access_token:
                return True
            supplied = self.headers.get("Authorization", "").removeprefix("Bearer ")
            return hmac.compare_digest(supplied, access_token)

        def do_POST(self) -> None:
            request_id = self.headers.get("X-Request-ID", str(uuid.uuid4()))[:128]
            started = time.perf_counter()
            if self.path != "/api/chat":
                self._json({"error": "not found"}, 404, request_id)
                return
            if not self._authorized():
                self._json({"error": "unauthorized"}, 401, request_id)
                return
            if not limiter.allow(self.client_address[0]):
                self._json({"error": "rate limit exceeded"}, 429, request_id)
                return
            if not capacity.acquire(blocking=False):
                self._json({"error": "service busy; retry later"}, 503, request_id)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0:
                    raise ValueError("invalid content length")
                if length > 64_000:
                    self._json({"error": "request too large"}, 413, request_id)
                    return
                payload = json.loads(self.rfile.read(length) or b"{}")
                result = service.chat(payload)
                status = 400 if "error" in result else 200
                self._json(result, status, request_id)
                LOGGER.info(json.dumps({"event": "chat", "request_id": request_id, "status": status, "refused": result.get("refused"), "reason": result.get("reason", ""), "duration_ms": round((time.perf_counter() - started) * 1000, 2)}))
            except (ValueError, json.JSONDecodeError) as exc:
                self._json({"error": str(exc)}, 400, request_id)
            except Exception:
                LOGGER.exception(json.dumps({"event": "chat_error", "request_id": request_id}))
                self._json({"error": "internal server error"}, 500, request_id)
            finally:
                capacity.release()

        def do_GET(self) -> None:
            request_id = self.headers.get("X-Request-ID", str(uuid.uuid4()))[:128]
            route = urlparse(self.path).path
            if route == "/api/health":
                self._json(service.health(), request_id=request_id)
                return
            if route.startswith("/api/source/"):
                if not self._authorized():
                    self._json({"error": "unauthorized"}, 401, request_id)
                    return
                result = service.source(unquote(route.removeprefix("/api/source/")))
                self._json(result or {"error": "source not found"}, 200 if result else 404, request_id)
                return
            relative = "index.html" if route == "/" else route.lstrip("/")
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", relative):
                self.send_error(404)
                return
            path = STATIC / relative
            if not path.is_file():
                self.send_error(404)
                return
            content = path.read_bytes()
            self.send_response(200)
            self._headers(request_id)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format: str, *args) -> None:
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the grounded 3GPP chat UI")
    parser.add_argument("--chunks", type=Path)
    parser.add_argument("--extra-chunks", type=Path, help="Provenance-locked evidence sidecar included in the persistent index")
    parser.add_argument("--glossary", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--dense-model", help="Local path or model ID for sentence-transformers dense retrieval")
    parser.add_argument("--reranker-model", help="Local path or model ID for a CrossEncoder reranker")
    parser.add_argument("--nli-model", help="Local path or model ID for an NLI verifier")
    parser.add_argument("--dense-revision")
    parser.add_argument("--reranker-revision")
    parser.add_argument("--nli-revision")
    parser.add_argument("--index-db", type=Path, help="Completed persistent hybrid index")
    parser.add_argument("--llm-model", help="Responses API model ID")
    parser.add_argument("--llm-base-url", default="https://api.openai.com/v1")
    parser.add_argument("--llm-api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--production", action="store_true", help="Require every production model, index, verifier, and LLM stage")
    parser.add_argument("--service-token-env", default="RAG3GPP_SERVICE_TOKEN")
    parser.add_argument("--requests-per-minute", type=int, default=60)
    parser.add_argument("--max-concurrent-requests", type=int, default=2)
    args = parser.parse_args()
    if args.production:
        args.chunks = args.chunks or Path("corpus/3gpp/chunks.jsonl")
        args.glossary = args.glossary or Path("corpus/3gpp/chunks.glossary.json")
        args.index_db = args.index_db or Path("corpus/3gpp/index.bge.sqlite3")
        args.dense_model = args.dense_model or "BAAI/bge-small-en-v1.5"
        args.reranker_model = args.reranker_model or "cross-encoder/ms-marco-MiniLM-L6-v2"
        args.nli_model = args.nli_model or "cross-encoder/nli-deberta-v3-small"
        args.dense_revision = args.dense_revision or "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
        args.reranker_revision = args.reranker_revision or "233902d25c440f23af6f7d6e94d2946bac0bee0a"
        args.nli_revision = args.nli_revision or "fa2804872c3b4bd748f38c0185cc85775361e735"
        args.llm_model = args.llm_model or os.environ.get("RAG3GPP_LLM_MODEL")
        if not args.llm_model:
            parser.error("--production requires --llm-model or RAG3GPP_LLM_MODEL")
    args.chunks = args.chunks or Path("data/sample_chunks.jsonl")
    glossary = json.loads(args.glossary.read_text("utf-8")) if args.glossary else {}
    selected = [args.dense_model, args.reranker_model, args.nli_model]
    if any(selected) and not all(selected):
        parser.error("production mode requires --dense-model, --reranker-model, and --nli-model together")
    embedder = SentenceTransformerEmbedder(args.dense_model, revision=args.dense_revision) if args.dense_model else None
    reranker = SentenceTransformerReranker(args.reranker_model, revision=args.reranker_revision) if args.reranker_model else None
    verifier = GroundednessVerifier(SentenceTransformerNLIJudge(args.nli_model, revision=args.nli_revision)) if args.nli_model else None
    api_key = os.environ.get(args.llm_api_key_env, "")
    if args.production and "api.openai.com" in args.llm_base_url and not api_key:
        parser.error(f"--production requires {args.llm_api_key_env} for the configured LLM endpoint")
    generator = GroundedGenerator(ResponsesAPIGenerator(args.llm_model, api_key, args.llm_base_url)) if args.llm_model else None
    chunks = load_chunks(args.chunks)
    if args.extra_chunks:
        chunks += load_chunks(args.extra_chunks)
    dense_index = SQLiteDenseIndex(args.index_db, chunks, embedder) if args.index_db and embedder else None
    sparse_index = SQLiteBM25Index(args.index_db, chunks) if args.index_db else None
    pipeline = RAGPipeline(chunks, glossary, generator=generator, verifier=verifier, embedder=embedder, reranker=reranker, dense_index=dense_index, sparse_index=sparse_index)
    mode = "production" if args.production else "local-models" if all(selected) else "offline"
    service = ChatService(pipeline, mode)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    access_token = os.environ.get(args.service_token_env, "")
    if args.production and not access_token:
        parser.error(f"--production requires {args.service_token_env} for API access control")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(service, access_token, args.requests_per_minute, args.max_concurrent_requests))
    print(f"Grounded 3GPP RAG available at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
