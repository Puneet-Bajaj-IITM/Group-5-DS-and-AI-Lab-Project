"""Hybrid index: BM25 + dense vectors over chunks, with metadata filtering applied before ranking."""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from ..retrieval import reciprocal_rank_fusion
from . import BUILD_DIR
from .documents import read_jsonl
from .species_cards import SOURCE_ID as SPECIES_CARD_SOURCE
from .textutil import tokenize

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QUERY_PREFIX = ""  # MiniLM needs none; e5/bge style models would set one here


class SentenceTransformerEmbedder:
    def __init__(self, model_name=DEFAULT_MODEL, batch_size=32):
        from sentence_transformers import SentenceTransformer
        self.name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")
        self.batch_size = batch_size
        self.max_seq_length = self.model.max_seq_length

    def encode(self, texts):
        return np.asarray(self.model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                                            show_progress_bar=False), dtype=np.float32)


class HashingEmbedder:
    """Deterministic bag-of-words embedder with no model download. For tests and offline smoke runs only."""

    name = "hashing-512"

    def __init__(self, dim=512):
        self.dim = dim

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            words = tokenize(text)
            for token in words + [a + "_" + b for a, b in zip(words, words[1:])]:
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                out[row, int.from_bytes(digest[:4], "little") % self.dim] += 1 if digest[4] & 1 else -1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


@dataclass
class Filters:
    audiences: frozenset = frozenset({"public", "policy", "legal"})
    statuses: frozenset = frozenset({"current"})
    languages: frozenset | None = None
    source_ids: frozenset | None = None
    exclude_risk_flags: frozenset = frozenset()
    exclude_only_topics: frozenset = frozenset()  # leave out a chunk that has topics and all of them are in here

    def allows(self, chunk):
        return (chunk["audience"] in self.audiences and chunk["status"] in self.statuses
                and (self.languages is None or chunk["language"] in self.languages)
                and (self.source_ids is None or chunk["source_id"] in self.source_ids)
                and not (self.exclude_risk_flags & set(chunk["risk_flags"]))
                and not (self.exclude_only_topics and chunk["topics"]
                         and set(chunk["topics"]) <= self.exclude_only_topics))


@dataclass
class Hit:
    chunk: dict
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    boosts: dict = field(default_factory=dict)


AUTHORITY_PRIOR = {"national_official": 1.10, "international_official": 1.06, "taxonomic_authority": 1.0,
                   "journal": 1.0, "academic": 0.98, "community": 0.92, "aggregator_open": 0.9, "aggregator": 0.85}
SPECIES_BOOST = 1.25
TOPIC_BOOST = 1.12


def card_allowed(chunk, species_ids):
    """A species card is only a candidate when the question is about that species: without a linked species the
    short cards would crowd out the guidance documents on general questions."""
    return chunk["source_id"] != SPECIES_CARD_SOURCE or bool(set(species_ids) & set(chunk["species_ids"]))


class HybridIndex:
    def __init__(self, chunks, embeddings, embedder):
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        self.chunks = chunks
        self.embeddings = embeddings
        self.embedder = embedder
        self.by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        self.bm25 = BM25Okapi([tokenize(c["embed_text"]) for c in chunks])

    @classmethod
    def build(cls, chunks, embedder):
        chunks = [c if isinstance(c, dict) else c.to_json() for c in chunks]
        vectors = embedder.encode([c["embed_text"] for c in chunks])
        return cls(chunks, vectors, embedder)

    def save(self, directory=BUILD_DIR):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.embeddings)
        digest = hashlib.sha256("".join(c["text_sha256"] for c in self.chunks).encode()).hexdigest()
        (directory / "index_meta.json").write_text(json.dumps({
            "embedder": self.embedder.name, "n_chunks": len(self.chunks), "dim": int(self.embeddings.shape[1]),
            "chunks_digest": digest}), encoding="utf-8")

    @classmethod
    def load(cls, embedder, directory=BUILD_DIR):
        directory = Path(directory)
        chunks = read_jsonl(directory / "chunks.jsonl")
        meta = json.loads((directory / "index_meta.json").read_text(encoding="utf-8"))
        digest = hashlib.sha256("".join(c["text_sha256"] for c in chunks).encode()).hexdigest()
        if meta["chunks_digest"] != digest or meta["embedder"] != embedder.name:
            raise ValueError("The saved embeddings do not match chunks.jsonl or the embedder; rebuild the index")
        return cls(chunks, np.load(directory / "embeddings.npy"), embedder)

    def search(self, query, *, k=6, filters=None, species_ids=(), topics=(), pool=40, rerank=True, mode="hybrid"):
        """mode: hybrid (BM25 + dense fused by RRF), bm25 or dense. Filters always apply before ranking."""
        filters = filters or Filters()
        allowed = np.array([filters.allows(c) and card_allowed(c, species_ids) for c in self.chunks])
        if not allowed.any() or not query.strip():
            return []
        tokens = tokenize(query)
        bm25_scores = np.asarray(self.bm25.get_scores(tokens)) if tokens else np.zeros(len(self.chunks))
        dense_scores = self.embeddings @ self.embedder.encode([QUERY_PREFIX + query])[0]
        bm25_scores = np.where(allowed, bm25_scores, -np.inf)
        dense_scores = np.where(allowed, dense_scores, -np.inf)
        bm25_order = [i for i in np.argsort(-bm25_scores, kind="stable")[:pool] if bm25_scores[i] > 0]
        dense_order = [i for i in np.argsort(-dense_scores, kind="stable")[:pool] if np.isfinite(dense_scores[i])]
        if mode == "bm25":
            dense_order = []
        elif mode == "dense":
            bm25_order = []
        elif mode != "hybrid":
            raise ValueError(f"unknown mode {mode!r}")
        ids = lambda order: [self.chunks[i]["chunk_id"] for i in order]
        fused = reciprocal_rank_fusion([ids(bm25_order), ids(dense_order)])
        bm25_rank = {cid: r for r, cid in enumerate(ids(bm25_order), 1)}
        dense_rank = {cid: r for r, cid in enumerate(ids(dense_order), 1)}
        scores = {}
        for cid in fused:
            rr = sum(1 / (60 + r[cid]) for r in (bm25_rank, dense_rank) if cid in r)
            scores[cid] = rr
        hits = []
        for cid in fused:
            chunk = self.by_id[cid]
            score, boosts = scores[cid], {}
            if rerank:
                prior = AUTHORITY_PRIOR.get(chunk["authority"], 1.0)
                if prior != 1.0:
                    boosts["authority"] = prior
                if species_ids and set(species_ids) & set(chunk["species_ids"]):
                    boosts["species"] = SPECIES_BOOST
                if topics and set(topics) & set(chunk["topics"]):
                    boosts["topic"] = TOPIC_BOOST
                for value in boosts.values():
                    score *= value
            hits.append(Hit(chunk, score, bm25_rank.get(cid), dense_rank.get(cid), boosts))
        hits.sort(key=lambda h: (-h.score, h.chunk["chunk_id"]))
        return hits[:k]
