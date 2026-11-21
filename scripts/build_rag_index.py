"""Build the RAG corpus and index: fetch -> ingest -> embed.

    PYTHONPATH=src python scripts/build_rag_index.py [--fetch] [--hashing]

--fetch downloads any registry source not yet in data/rag/raw/ (existing downloads are reused).
--hashing uses the no-download hashing embedder (smoke runs only; retrieval quality is much lower).
"""

import argparse
import json
import time

from serpentguard.rag.fetch import fetch_all
from serpentguard.rag.index import HashingEmbedder, HybridIndex, SentenceTransformerEmbedder
from serpentguard.rag.ingest import build_corpus


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--hashing", action="store_true")
    args = parser.parse_args()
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
