"""Ingestion: registry -> raw files -> Documents -> Chunks -> tagged, species-linked, de-duplicated JSONL."""

import json
import re
from collections import Counter
from dataclasses import asdict

from . import BUILD_DIR
from .adapters import parse_html, parse_pdf
from .chunking import chunk_document
from .documents import Document, write_jsonl
from .fetch import manifest_path, raw_path
from .registry import ingestible, load_sources
from . import species_cards
from .species import SpeciesLinker
from .tagging import apply_tags

AUTHORITY_RANK = {"national_official": 0, "international_official": 1, "taxonomic_authority": 2,
                  "journal": 3, "academic": 4, "community": 5, "aggregator_open": 6, "aggregator": 7}
STATUS_RANK = {"current": 0, "draft": 1, "superseded": 2}
MIN_CHUNK_WORDS = 6


def build_document(source, manifest):
    path = raw_path(source)
    blocks = parse_pdf(path) if source.fmt == "pdf" else parse_html(path)
    return Document(
        doc_id=source.source_id, source_id=source.source_id, title=source.name, organization=source.organization,
        url=source.url, fmt=source.fmt, audience=source.audience, authority=source.authority, status=source.status,
        language=source.language, published=source.published, licence_status=source.licence_status,
        retrieved_at_utc=manifest["retrieved_at_utc"], sha256=manifest["sha256"], blocks=blocks,
    )


def dedupe(chunks):
    """Drop exact-duplicate text. Keep the copy from the most authoritative, most current source."""
    best = {}
    for chunk in chunks:
        key = chunk.text_sha256
        rank = (STATUS_RANK.get(chunk.status, 9), AUTHORITY_RANK.get(chunk.authority, 9))
        if key not in best or rank < best[key][0]:
            best[key] = (rank, chunk)
    keep = {id(item[1]) for item in best.values()}
    return [chunk for chunk in chunks if id(chunk) in keep], len(chunks) - len(keep)


def looks_like_toc(text):
    """A table of contents or index: many small page numbers, almost no full sentences."""
    words = text.split()
    if len(words) < 12:
        return False
    numbers = len(re.findall(r"(?<=\s)\d{1,3}(?=\s|$)", text))
    periods = len(re.findall(r"[a-z]\.(?:\s|$)", text))
    return numbers / len(words) > 0.08 and periods / len(words) < 0.03


def looks_like_references(text):
    """A bibliography: starts with 'References' or is dense with years, DOIs and 'et al'."""
    if re.match(r"\s*(references|bibliography|further reading)\b", text, re.I):
        return True
    words = max(1, len(text.split()))
    cites = len(re.findall(r"\((?:19|20)\d{2}[a-z]?\)|\bet al\b|\bdoi\b|https?://|\bpp?\.\s?\d", text, re.I))
    # Author lists in either style: "Bush SP, Green SM," (Vancouver) or "Whitaker, R., &" (APA).
    authors = len(re.findall(r"\b[A-Z][a-z]+ [A-Z]{1,3}[,.]|\b[A-Z][a-z]+, (?:[A-Z]\.\s?)+[,&]", text))
    journal = len(re.findall(r"\b(?:19|20)\d{2}\s?(?:[A-Z][a-z]{2})?;\s?\d+", text))  # "2004 Dec;44(6)"
    return (cites + authors + journal) / words > 0.04


def usable(chunk):
    words = len(chunk.text.split())
    letters = sum(c.isalpha() for c in chunk.text)
    if chunk.kind == "table" and words < 12:
        return False
    if len(chunk.text) / max(1, words) > 11:  # run-together overprint text, not real words
        return False
    return words >= MIN_CHUNK_WORDS and letters / max(1, len(chunk.text)) > 0.45 and not looks_like_toc(chunk.text) and not looks_like_references(chunk.text)


def build_corpus(out_dir=BUILD_DIR, *, linker=None, sources=None):
    linker = linker or SpeciesLinker()
    report = {"sources": {}, "skipped": {}}
    all_chunks, documents = [], []
    for source in sources if sources is not None else ingestible(load_sources(), local=True):
        if source.ingest == "local":
            # Written from a project file, not downloaded: one card per species of the app's list.
            chunks = species_cards.build_chunks(source, linker.species_path)
            all_chunks.extend(chunks)
            documents.append(species_cards.document_row(source, 2 * len(chunks)))
            report["sources"][source.source_id] = {
                "title": source.name, "status": source.status, "blocks": 2 * len(chunks), "chunks": len(chunks),
                "tokens_mean": round(sum(c.n_tokens for c in chunks) / len(chunks), 1),
                "tokens_max": max(c.n_tokens for c in chunks), "audience": {source.audience: len(chunks)},
                "with_species": len(chunks), "risk_flags": {}}
            continue
        manifest_file = manifest_path(source)
        if not manifest_file.exists():
            report["skipped"][source.source_id] = "not downloaded"
            continue
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if not manifest.get("ok"):
            report["skipped"][source.source_id] = f"download failed: {manifest.get('error')}"
            continue
        document = build_document(source, manifest)
        chunks = [c for c in chunk_document(document) if usable(c)]
        if not chunks:
            report["skipped"][source.source_id] = "no extractable text (page is rendered by JavaScript)"
            continue
        for chunk in chunks:
            apply_tags(chunk)
            linker.tag_chunk(chunk)
        all_chunks.extend(chunks)
        documents.append({**{k: v for k, v in asdict(document).items() if k != "blocks"},
                          "n_blocks": len(document.blocks)})
        tokens = [c.n_tokens for c in chunks]
        report["sources"][source.source_id] = {
            "title": source.name, "status": source.status, "blocks": len(document.blocks), "chunks": len(chunks),
            "tokens_mean": round(sum(tokens) / max(1, len(tokens)), 1), "tokens_max": max(tokens or [0]),
            "audience": dict(Counter(c.audience for c in chunks)),
            "with_species": sum(bool(c.species_ids) for c in chunks),
            "risk_flags": dict(Counter(f for c in chunks for f in c.risk_flags)),
        }
    all_chunks, removed = dedupe(all_chunks)
    ids = [c.chunk_id for c in all_chunks]
    if len(ids) != len(set(ids)):
        duplicates = [i for i, n in Counter(ids).items() if n > 1][:5]
        raise ValueError(f"Duplicate chunk ids: {duplicates}")
    report["duplicates_removed"] = removed
    report["total_chunks"] = len(all_chunks)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "documents.jsonl", documents)
    write_jsonl(out_dir / "chunks.jsonl", [c.to_json() for c in all_chunks])
    (out_dir / "ingest_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return all_chunks, report


if __name__ == "__main__":
    _, summary = build_corpus()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
