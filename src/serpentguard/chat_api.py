"""Phone chat API. Run with PYTHONPATH=src python -m serpentguard.chat_api."""

import argparse
import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from http import HTTPStatus
from socketserver import ThreadingMixIn
from wsgiref.simple_server import WSGIServer, make_server

from .rag.chat import ChatPipeline
from .rag.generate import GeneratorError, OpenAICompatibleGenerator
from .rag.index import HybridIndex, SentenceTransformerEmbedder
from .rag.species import SpeciesLinker
from .rag.query import is_emergency

MAX_BODY = 32768


class BadRequest(ValueError):
    pass


def validate_request(data, linker):
    if not isinstance(data, dict):
        raise BadRequest("Expected a JSON object.")
    for key, limit in (("conversation_id", 100), ("message_id", 100), ("question", 4000)):
        value = data.get(key)
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            raise BadRequest(f"Invalid {key}.")
    history = data.get("history", [])
    if not isinstance(history, list) or len(history) > 4:
        raise BadRequest("History must contain at most four messages.")
    for turn in history:
        if (not isinstance(turn, dict) or not isinstance(turn.get("role"), str)
                or turn["role"] not in {"user", "assistant"}
                or not isinstance(turn.get("content"), str) or len(turn["content"]) > 2000):
            raise BadRequest("Invalid history message.")
    identification = data.get("identification")
    if identification is not None:
        if not isinstance(identification, dict):
            raise BadRequest("Invalid identification.")
        sid, confidence = identification.get("species_id"), identification.get("confidence")
        if sid is not None and (type(sid) is not int or sid not in linker.species):
            raise BadRequest("Unknown species ID.")
        if confidence is not None and (type(confidence) not in (int, float) or not 0 <= confidence <= 1):
            raise BadRequest("Invalid identification confidence.")
        if type(identification.get("is_demo", False)) is not bool:
            raise BadRequest("Invalid demo flag.")
    return history, identification


def make_app(pipeline):
    # A single worker bounds local model load. Cache retries without persisting chat text.
    worker = threading.Lock()
    cache = OrderedDict()

    def reply(start_response, status, body):
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        start_response(f"{status} {HTTPStatus(status).phrase}", [
            ("Content-Type", "application/json; charset=utf-8"),
            ("Content-Length", str(len(encoded))), ("Cache-Control", "no-store"),
        ])
        return [encoded]

    def application(environ, start_response):
        path, method = environ.get("PATH_INFO"), environ.get("REQUEST_METHOD")
        if path == "/health" and method == "GET":
            return reply(start_response, 200, {"ready": True, "generator": pipeline.generator.name})
        if path != "/chat":
            return reply(start_response, 404, {"error": "Endpoint not found."})
        if method != "POST":
            return reply(start_response, 405, {"error": "Use POST for chat."})
        try:
            length = int(environ.get("CONTENT_LENGTH") or 0)
            if length <= 0 or length > MAX_BODY:
                return reply(start_response, 413, {"error": "Invalid request size."})
            if environ.get("CONTENT_TYPE", "").split(";")[0] != "application/json":
                return reply(start_response, 415, {"error": "Use application/json."})
            data = json.loads(environ["wsgi.input"].read(length))
            history, identification = validate_request(data, pipeline.linker)
        except (ValueError, UnicodeError) as error:
            return reply(start_response, 400, {"error": str(error) if isinstance(error, BadRequest) else "Invalid JSON request."})
        if is_emergency(data["question"], data["question"]):
            result = pipeline.answer(data["question"], fast_emergency=True)
            return reply(start_response, 200, {
                "conversation_id": data["conversation_id"], "message_id": data["message_id"],
                "route": result.route, "answer": result.answer, "citations": result.citations,
                "cards": result.cards, "fallback_used": result.fallback_used,
            })
        if not worker.acquire(blocking=False):
            return reply(start_response, 503, {"error": "Chat is busy. Please retry shortly."})
        try:
            key = (data["conversation_id"], data["message_id"])
            digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
            now = time.monotonic()
            while cache and (len(cache) > 128 or next(iter(cache.values()))[0] < now - 900):
                cache.popitem(last=False)
            if key in cache:
                _, previous_digest, response = cache[key]
                if previous_digest != digest:
                    return reply(start_response, 409, {"error": "This message ID was already used for another request."})
                return reply(start_response, 200, response)
            result = pipeline.answer(data["question"], history=history, identification=identification,
                                     fast_emergency=True)
            response = {"conversation_id": key[0], "message_id": key[1], "route": result.route,
                        "answer": result.answer, "citations": result.citations, "cards": result.cards,
                        "fallback_used": result.fallback_used}
            cache[key] = (now, digest, response)
            return reply(start_response, 200, response)
        except Exception:
            logging.exception("Chat request failed")
            return reply(start_response, 503, {"error": "Chat is temporarily unavailable. Please retry."})
        finally:
            worker.release()

    return application


class ThreadedServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True


def warm_up(generator):
    """Load the model into memory before the first user request; a cold load can exceed the 30 s timeout.
    A failure is reported, not fatal: chat still answers with cited source extracts."""
    print(f"Loading {generator.name}...", flush=True)
    try:
        OpenAICompatibleGenerator(base_url=generator.base_url, model=generator.model, api_key=generator.api_key,
                                  timeout=300, extra=generator.extra).chat(
            [{"role": "user", "content": "Reply with OK."}], max_tokens=5)
        print("Model ready.", flush=True)
    except GeneratorError as error:
        print(f"Model unavailable ({error}); chat will fall back to source extracts.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()
    print("Loading chat index and source cards...", flush=True)
    index = HybridIndex.load(SentenceTransformerEmbedder())
    generator = OpenAICompatibleGenerator(timeout=30)
    pipeline = ChatPipeline(index, SpeciesLinker(), generator)
    warm_up(generator)
    with make_server(args.host, args.port, make_app(pipeline), server_class=ThreadedServer) as server:
        print(f"Chat ready at http://{args.host}:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
