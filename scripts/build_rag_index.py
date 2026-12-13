"""Build the RAG corpus and index: fetch -> ingest -> embed.

    PYTHONPATH=src python scripts/build_rag_index.py [--fetch] [--hashing]
    PYTHONPATH=src python scripts/build_rag_index.py --species-cards [--no-embeddings]

--fetch downloads any registry source not yet in data/rag/raw/ (existing downloads are reused).
--hashing uses the no-download hashing embedder (smoke runs only; retrieval quality is much lower).
--species-cards adds or refreshes only the species cards (S42, written from app/assets/species.json) in the existing
build: nothing is fetched and the other sources' chunks are kept as they are. The index is embedded again unless
--no-embeddings is given (the BM25 files are enough for scripts/export_chat_pack.py; embeddings.npy is then removed).
A full build includes the species cards too.
"""

import argparse
import json
import time

from serpentguard.rag.fetch import fetch_all
from serpentguard.rag.index import HashingEmbedder, HybridIndex, SentenceTransformerEmbedder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--hashing", action="store_true")
    parser.add_argument("--species-cards", action="store_true")
    parser.add_argument("--no-embeddings", action="store_true")
    args = parser.parse_args()
    if args.species_cards:
        from serpentguard.rag import species_cards
        embedder = None if args.no_embeddings else HashingEmbedder() if args.hashing else SentenceTransformerEmbedder()
        chunks, embedded = species_cards.refresh(embedder=embedder)
        print(f"{len(chunks)} chunks including the species cards; "
              + ("index embedded again" if embedded else "BM25 files only: embeddings.npy removed, rebuild it before dense search"))
        return
    from serpentguard.rag.ingest import build_corpus  # needs beautifulsoup4 and lxml, which --species-cards does not
    if args.fetch:
        for item in fetch_all():
            print("fetch", "ok " if item["ok"] else "FAIL", item["source_id"], item.get("error", ""))
    start = time.time()
    chunks, report = build_corpus()
    print(f"ingested {report['total_chunks']} chunks; skipped: {json.dumps(report['skipped'])}")
    embedder = HashingEmbedder() if args.hashing else SentenceTransformerEmbedder()
    index = HybridIndex.build(chunks, embedder)
    index.save()
    print(f"index built with {embedder.name} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
