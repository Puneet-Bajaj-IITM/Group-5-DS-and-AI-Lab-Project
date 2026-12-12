"""The chat pipeline.

    question
      -> understand (language, translation, intent, emergency, species)
      -> emergency?  pinned first-aid cards go first, verbatim from official sources (no LLM involved)
      -> retrieve    hybrid BM25 + dense, filtered to lay-reader audiences and current documents
      -> generate    grounded, cited answer in the user's language
      -> guardrails  citations, unsafe advice, doses, grounding; on failure an extractive fallback replaces it
"""

import json
import re
import time
from dataclasses import asdict, dataclass, field

from . import RAG_DIR
from .generate import GeneratorError, build_messages
from .guardrails import check_answer, fallback_answer
from .index import Filters
from .query import is_emergency, understand

PINNED_CARDS = RAG_DIR / "pinned_cards.json"
PUBLIC = Filters()
OUT_OF_SCOPE_REPLY = ("I can only help with snakes and snakebite safety in India: first aid, prevention, "
                      "identification and what to do when you see a snake.")


@dataclass
class ChatResponse:
    route: str
    query: dict
    cards: list = field(default_factory=list)
    answer: str = ""
    citations: list = field(default_factory=list)
    retrieved: list = field(default_factory=list)
    guardrail: dict = field(default_factory=dict)
    fallback_used: bool = False
    timings_ms: dict = field(default_factory=dict)

    def to_json(self):
        return asdict(self)


def load_cards(index, path=PINNED_CARDS):
    """Resolve pinned cards against the index. A card whose source text changed is an error, not a silent skip."""
    cards = json.loads(path.read_text(encoding="utf-8"))
    resolved = []
    for card in cards:
        chunk = index.by_id.get(card["chunk_id"])
        if chunk is None or chunk["text_sha256"] != card["text_sha256"]:
            raise ValueError(f"Pinned card {card['card_id']} no longer matches the corpus; re-review it")
        resolved.append({**card, "text": chunk["text"], "source_name": chunk["source_name"],
                         "source_url": chunk["source_url"], "page": chunk["page_start"]})
    return resolved


class ChatPipeline:
    def __init__(self, index, linker, generator, *, cards=None, k=5, filters=PUBLIC):
        self.index, self.linker, self.generator = index, linker, generator
        self.cards = cards if cards is not None else load_cards(index)
        self.k, self.filters = k, filters

    def retrieve(self, info):
        query = info.english
        if info.species_ids:  # make the species explicit for the dense retriever too
            query += " " + " ".join(self.linker.name(s) for s in info.species_ids)
        return self.index.search(query, k=self.k, filters=self.filters, species_ids=info.species_ids,
                                 topics=info.topics)

    def answer(self, question, *, history=(), identification=None, fast_emergency=False):
        timings, start = {}, time.perf_counter()
        # The phone's emergency route must not wait for translation or generation.
        if fast_emergency and is_emergency(question, question):
            info = understand(question, linker=self.linker)
            return ChatResponse(route="emergency", query=asdict(info), cards=self.cards)
        info = understand(question, generator=self.generator, linker=self.linker)
        if fast_emergency and info.emergency:
            return ChatResponse(route="emergency", query=asdict(info), cards=self.cards)
        self._apply_context(info, history, identification)
        timings["understand"] = round((time.perf_counter() - start) * 1000)
        response = ChatResponse(route="rag", query=asdict(info))
        if info.emergency:
            response.route = "emergency"
            response.cards = self.cards
        if info.intent == "out_of_scope":
            response.route = "out_of_scope"
            response.answer = OUT_OF_SCOPE_REPLY
            return response

        t = time.perf_counter()
        hits = self.retrieve(info)
        timings["retrieve"] = round((time.perf_counter() - t) * 1000)
        response.retrieved = [{"n": n, "chunk_id": h.chunk["chunk_id"], "score": round(h.score, 5),
                               "source_id": h.chunk["source_id"], "boosts": h.boosts}
                              for n, h in enumerate(hits, 1)]

        t = time.perf_counter()
        try:
            answer = self.generator.chat(build_messages(info, hits, history=history)) if hits else ""
        except GeneratorError as error:
            answer = ""
            response.guardrail = {"passed": False, "violations": [f"generator error: {error}"]}
        timings["generate"] = round((time.perf_counter() - t) * 1000)

        if answer:
            result = check_answer(answer, hits, language="en" if info.language == "en" else info.language)
            response.guardrail = {"passed": result.passed, "violations": result.violations,
                                  "removed_sentences": len(result.removed), "grounding": result.grounding}
            cited = result.citations
            answer = result.answer or answer
        else:
            result, cited = None, []
            response.guardrail.setdefault("passed", False)
            response.guardrail.setdefault("violations", ["no answer generated" if hits else "nothing retrieved"])
        if result is None or not result.passed:
            answer = fallback_answer(hits)
            response.fallback_used = True
            cited = list(range(1, min(2, len(hits)) + 1))
        response.answer = answer
        response.citations = [
            {"n": n, "chunk_id": hits[n - 1].chunk["chunk_id"], "source_name": hits[n - 1].chunk["source_name"],
             "url": hits[n - 1].chunk["source_url"], "page": hits[n - 1].chunk["page_start"],
             "section": " > ".join(hits[n - 1].chunk["section_path"][-2:]),
             "published": hits[n - 1].chunk["published"]}
            for n in cited if 1 <= n <= len(hits)]
        timings["total"] = round((time.perf_counter() - start) * 1000)
        response.timings_ms = timings
        return response

    def _apply_context(self, info, history, identification):
        """Resolve references before retrieval, preserving explicit names and intent."""
        if info.intent == "out_of_scope" or info.species_ids or info.species_groups:
            return
        referring = re.search(r"\b(it|its|they|their|them|this snake|that snake|this species|that species|"
                              r"identification|my result|what about|and where|and how)\b", info.english, re.I)
        if not referring:
            return
        context = ""
        for turn in reversed(list(history)):
            if turn.get("role") == "user":
                ids, evidence = self.linker.link(turn["content"])
                groups = [e["alias"] for e in evidence if e["kind"] == "group"]
                if ids or groups:
                    info.species_ids = ids
                    info.species_groups = groups
                    context = " ".join([self.linker.name(sid) for sid in ids] + groups)
                    break
        if not context and identification:
            sid = identification.get("species_id")
            if sid in self.linker.species:
                info.species_ids = [sid]
                context = (f"Classifier suggestion: {self.linker.name(sid)}. "
                           f"Confidence: {identification.get('confidence')}. "
                           f"Demo result: {identification.get('is_demo', False)}. "
                           "This is an uncertain model suggestion.")
        if not context and history:
            context = next((turn["content"] for turn in reversed(list(history))
                            if turn.get("role") == "user"), "")
        if context:
            info.english += "\nConversation context: " + context[:800]
            info.original += "\nConversation context: " + context[:800]
            info.notes.append("resolved conversational reference before retrieval")
