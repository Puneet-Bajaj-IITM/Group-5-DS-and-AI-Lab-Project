"""SerpentGuard RAG: source registry, ingestion, hybrid retrieval and grounded generation."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAG_DIR = ROOT / "data" / "rag"
RAW_DIR = RAG_DIR / "raw"
BUILD_DIR = RAG_DIR / "build"
SOURCES_CSV = RAG_DIR / "sources.csv"
