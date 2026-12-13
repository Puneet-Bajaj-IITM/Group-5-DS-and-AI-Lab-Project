"""Species cards: one short passage per species of the app's list, so every species has something to retrieve.

The text is written from the fields of app/assets/species.json only (name, family, genus, WHO category, the app's
dangerous flag and its basis, local names). Cards are tagged species_id and linked to their own species id; the
species linker is not run on them, because a local name could otherwise point a card at the wrong species.
"""

import hashlib
import json
from dataclasses import asdict

from . import BUILD_DIR
from .chunking import chunk_document
from .documents import Block, Document, read_jsonl, write_jsonl
from .registry import load_sources
from .species import SPECIES_JSON

SOURCE_ID = "S42"
LANGUAGE_NAMES = {"hi": "Hindi", "mr": "Marathi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "kn": "Kannada",
                  "ml": "Malayalam"}
WHO_LABELS = {"1": "Category 1", "2": "Category 2", "not_listed": "not listed"}
BASIS_TEXT = {
    "who_category_1": "WHO Category 1",
    "who_category_2": "WHO Category 2",
    "who_guideline_named": "named as medically important in the WHO guideline",
    "venomous_family": "from a venomous family, though not on the WHO list",
    "none": "not on the WHO list and not from a venomous family",
}
NOT_DANGEROUS_NOTE = "Even so, keep a safe distance and do not handle it; photo identification can be wrong."


def display_name(row):
    return f"{row['common']} ({row['species']})" if row["common"] else row["species"]


def local_names(row):
    names = [f"{item['latin'] or item['name']} ({LANGUAGE_NAMES.get(item['lang'], item['lang'])}: {item['name']})"
             for item in row.get("regional", []) if item.get("name")]
    return ", ".join(names) if names else "not recorded"


def card_text(row):
    verdict = "dangerous" if row["dangerous"] else "not dangerous"
    parts = [
        f"{display_name(row)}, family {row['family']}, genus {row['genus']}.",
        f"WHO list of medically important snakes in South-East Asia: {WHO_LABELS[row['who']]}.",
        f"SerpentGuard treats it as {verdict} ({BASIS_TEXT[row['basis']]}).",
        f"Local names: {local_names(row)}.",
    ]
    if not row["dangerous"]:
        parts.append(NOT_DANGEROUS_NOTE)
    return " ".join(parts)


def species_source(sources=None):
    for source in sources if sources is not None else load_sources():
        if source.source_id == SOURCE_ID:
            return source
    raise ValueError(f"{SOURCE_ID} (the species list) is missing from the source registry")


def build_chunks(source, species_path=SPECIES_JSON):
    """One chunk per species, in species id order: topics species_id, linked to the species the card is about."""
    rows = json.load(open(species_path, encoding="utf-8"))
    document = Document(
        doc_id=source.source_id, source_id=source.source_id, title=source.name, organization=source.organization,
        url=source.url, fmt=source.fmt, audience=source.audience, authority=source.authority, status=source.status,
        language=source.language, published=source.published, licence_status=source.licence_status,
        retrieved_at_utc="", sha256="",
        blocks=[block for row in rows for block in (Block("heading", display_name(row), None, 1),
                                                    Block("paragraph", card_text(row)))],
    )
    chunks = chunk_document(document)
    if len(chunks) != len(rows):
        raise ValueError(f"expected one card per species, got {len(chunks)} chunks for {len(rows)} species")
    for chunk, row in zip(chunks, rows):
        chunk.topics, chunk.risk_flags = ["species_id"], []
        chunk.species_ids = [row["id"]]
        chunk.species_match = [{"alias": row["species"], "species_id": row["id"], "kind": "species_card"}]
    return chunks


def document_row(source, n_blocks):
    return {"doc_id": source.source_id, "source_id": source.source_id, "title": source.name,
            "organization": source.organization, "url": source.url, "fmt": source.fmt, "audience": source.audience,
            "authority": source.authority, "status": source.status, "language": source.language,
            "published": source.published, "licence_status": source.licence_status, "retrieved_at_utc": "",
            "sha256": "", "n_blocks": n_blocks}


def refresh(build_dir=BUILD_DIR, *, embedder=None, sources=None, species_path=SPECIES_JSON):
    """Add (or replace) the species cards in an existing build without fetching or re-parsing any document.

    The other sources' chunks are kept exactly as they are. With an [embedder] the whole index is embedded again
    and saved; without one the BM25 files are written and embeddings.npy is removed, because it no longer matches
    chunks.jsonl (run scripts/build_rag_index.py --species-cards with sentence-transformers installed to rebuild it).
    """
    from .index import HybridIndex  # numpy and rank_bm25 are only needed here
    source = species_source(sources)
    kept = [c for c in read_jsonl(build_dir / "chunks.jsonl") if c["source_id"] != SOURCE_ID]
    cards = [chunk.to_json() for chunk in build_chunks(source, species_path)]
    chunks = kept + cards
    ids = [c["chunk_id"] for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk ids after adding the species cards")
    write_jsonl(build_dir / "chunks.jsonl", chunks)
    documents = [d for d in read_jsonl(build_dir / "documents.jsonl") if d["source_id"] != SOURCE_ID]
    write_jsonl(build_dir / "documents.jsonl", documents + [document_row(source, 2 * len(cards))])
    report_path = build_dir / "ingest_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["sources"][SOURCE_ID] = {
        "title": source.name, "status": source.status, "blocks": 2 * len(cards), "chunks": len(cards),
        "tokens_mean": round(sum(c["n_tokens"] for c in cards) / len(cards), 1),
        "tokens_max": max(c["n_tokens"] for c in cards), "audience": {source.audience: len(cards)},
        "with_species": len(cards), "risk_flags": {}}
    report["total_chunks"] = len(chunks)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if embedder is not None:
        HybridIndex.build(chunks, embedder).save(build_dir)
        return chunks, True
    (build_dir / "embeddings.npy").unlink(missing_ok=True)
    digest = hashlib.sha256("".join(c["text_sha256"] for c in chunks).encode()).hexdigest()
    meta = json.loads((build_dir / "index_meta.json").read_text(encoding="utf-8"))
    meta.update(embedder="none (BM25-only refresh)", n_chunks=len(chunks), chunks_digest=digest)
    (build_dir / "index_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return chunks, False


if __name__ == "__main__":
    for chunk in build_chunks(species_source())[:3]:
        print(json.dumps(asdict(chunk), indent=2, ensure_ascii=False))
