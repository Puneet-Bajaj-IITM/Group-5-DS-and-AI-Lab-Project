"""Export the offline chat knowledge pack the phone app ships: app/assets/chat/knowledge.json.

The pack is built from the reference index in data/rag/build/ (chunks.jsonl + index_meta.json) and the reviewed
data files in data/rag/. It needs only numpy and rank-bm25 (no torch, no sentence-transformers): BM25 does not use
the embeddings, so the reference index is rebuilt here with zero vectors and a stub embedder.

    python scripts/export_chat_pack.py            # writes app/assets/chat/knowledge.json
    python scripts/export_chat_pack.py --check    # exit 1 if the committed file differs from a fresh export

The output is deterministic (fixed key order, compact JSON, UTF-8, LF line endings).
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from serpentguard.rag import BUILD_DIR, RAG_DIR  # noqa: E402
from serpentguard.rag import chat as rag_chat  # noqa: E402
from serpentguard.rag import generate, guardrails, index as rag_index, query, species, textutil  # noqa: E402
from serpentguard.rag.documents import read_jsonl  # noqa: E402

OUT = ROOT / "app" / "assets" / "chat" / "knowledge.json"
EMBED_DIM = 384
CHUNK_FIELDS = ["chunk_id", "text", "embed_text", "source_id", "source_name", "source_url", "published", "page_start",
                "section_path", "status", "audience", "language", "authority", "topics", "species_ids", "risk_flags",
                "text_sha256"]
# rank_bm25 0.2.2 BM25Okapi defaults, which HybridIndex uses (it passes no parameters).
BM25_PARAMS = {"k1": 1.5, "b": 0.75, "epsilon": 0.25}


class StubEmbedder:
    """BM25 never touches the vectors; this keeps the export free of sentence-transformers and torch."""

    name = "stub-zero-384"

    def encode(self, texts):
        return np.zeros((len(texts), EMBED_DIM), dtype=np.float32)


def load_reference_index(build_dir=BUILD_DIR):
    """The reference HybridIndex over data/rag/build/chunks.jsonl with zero embeddings. Verifies the chunks digest."""
    chunks = read_jsonl(Path(build_dir) / "chunks.jsonl")
    meta = json.loads((Path(build_dir) / "index_meta.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256("".join(c["text_sha256"] for c in chunks).encode()).hexdigest()
    if digest != meta["chunks_digest"] or len(chunks) != meta["n_chunks"]:
        raise SystemExit(f"data/rag/build is stale: chunks digest {digest} != index_meta {meta['chunks_digest']}")
    index = rag_index.HybridIndex(chunks, np.zeros((len(chunks), EMBED_DIM), dtype=np.float32), StubEmbedder())
    return index, meta


def regex_source(compiled):
    return {"pattern": compiled.pattern, "ignorecase": bool(compiled.flags & 2)}  # re.I == 2


def build_constants():
    unsafe = {name: pattern for name, pattern in guardrails.UNSAFE_ADVICE.items()}
    return {
        "search": {"pool": 40, "rrf_k": 60, "default_k": 5, "authority_prior": rag_index.AUTHORITY_PRIOR,
                   "species_boost": rag_index.SPECIES_BOOST, "topic_boost": rag_index.TOPIC_BOOST,
                   "species_card_source": rag_index.SPECIES_CARD_SOURCE,
                   "public_filter": {"audiences": sorted(rag_chat.PUBLIC.audiences),
                                     "statuses": sorted(rag_chat.PUBLIC.statuses)},
                   "boost_order": ["authority", "species", "topic"]},
        "stopwords": sorted(textutil.STOPWORDS),
        "scripts": {lang: list(span) for lang, span in query.SCRIPTS.items()},
        "language_names": query.LANGUAGE_NAMES,
        "intent_topics": query.INTENT_TOPICS,
        "intent_queries": query.INTENT_QUERIES,
        "intent_rules": [[name, pattern] for name, pattern in query.INTENT_RULES],
        "group_genera": species.GROUP_GENERA,
        "prompts": {"system": generate.SYSTEM_PROMPT, "emergency_note": generate.EMERGENCY_NOTE,
                    "translate": query.TRANSLATE_PROMPT, "out_of_scope_reply": rag_chat.OUT_OF_SCOPE_REPLY,
                    "no_sources_fallback": guardrails.fallback_answer([])},
        "guardrails": {"grounding_min": guardrails.GROUNDING_MIN, "min_kept_share": guardrails.MIN_KEPT_SHARE,
                       "unsafe_advice": unsafe},
        # Informational: the Python source of every regex, for diffing against the Dart ports.
        "regex_sources": {
            "query.HINGLISH": regex_source(query.HINGLISH), "query.PERSON": {"pattern": query.PERSON, "ignorecase": True},
            "query.BITE_EVENT": regex_source(query.BITE_EVENT), "query.URGENCY": regex_source(query.URGENCY),
            "query.HYPOTHETICAL": regex_source(query.HYPOTHETICAL), "query.NATIVE_BITE": regex_source(query.NATIVE_BITE),
            "query.ROMAN_BITE": regex_source(query.ROMAN_BITE),
            "guardrails.CITATION": regex_source(guardrails.CITATION),
            "guardrails.SENTENCE_SPLIT": regex_source(guardrails.SENTENCE_SPLIT),
            "guardrails.NEGATION": regex_source(guardrails.NEGATION), "guardrails.DOSE": regex_source(guardrails.DOSE),
            "guardrails.REFUSAL": regex_source(guardrails.REFUSAL),
            "guardrails.REFERRAL": regex_source(guardrails.REFERRAL),
            "chat.referring": {"pattern": r"\b(it|its|they|their|them|this snake|that snake|this species|that species|"
                                          r"identification|my result|what about|and where|and how)\b",
                               "ignorecase": True},
        },
    }


def build_pack():
    index, meta = load_reference_index()
    chunks = []
    for chunk in index.chunks:
        row = {field: chunk[field] for field in CHUNK_FIELDS}
        if row["embed_text"] == row["text"]:
            del row["embed_text"]  # Dart falls back to text
        chunks.append(row)
    with open(RAG_DIR / "species_aliases.csv", encoding="utf-8", newline="") as file:
        aliases = [dict(row) for row in csv.DictReader(file)]
    return {
        "format": 1,
        "built_from": {"n_chunks": meta["n_chunks"], "chunks_digest": meta["chunks_digest"]},
        "bm25": BM25_PARAMS,
        "chunks": chunks,
        "pinned_cards": rag_chat.load_cards(index),
        "species_aliases": aliases,
        "constants": build_constants(),
    }


def dumps(pack):
    return json.dumps(pack, ensure_ascii=False, separators=(",", ":")) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="fail if the committed pack differs from a fresh export")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    data = dumps(build_pack()).encode("utf-8")
    if args.check:
        same = args.out.exists() and args.out.read_bytes() == data
        print("knowledge pack is up to date" if same else "knowledge pack is OUT OF DATE; rerun this script")
        sys.exit(0 if same else 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    print(f"wrote {args.out} ({len(data):,} bytes, sha256 {hashlib.sha256(data).hexdigest()[:16]})")


if __name__ == "__main__":
    main()
