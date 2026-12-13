"""The source registry: which sources exist, and which of them may be ingested."""

import csv
from dataclasses import dataclass

from . import SOURCES_CSV

AUDIENCES = {"public", "clinician", "policy", "legal", "taxonomy", "reference", "observation", "images", "service", "ecology"}
STATUSES = {"current", "draft", "superseded"}
INGEST = {"yes", "no", "structured", "local"}  # local: generated from a project file, never downloaded


@dataclass(frozen=True)
class Source:
    source_id: str
    name: str
    organization: str
    url: str
    fmt: str
    audience: str
    authority: str
    status: str
    ingest: str
    language: str
    published: str
    licence_status: str
    note: str


def load_sources(path=SOURCES_CSV):
    """Read and validate the registry. Raises ValueError on a malformed row."""
    with open(path, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    sources, seen = [], set()
    for row in rows:
        source = Source(**{key: (row[key] or "").strip() for key in Source.__dataclass_fields__})
        if not source.source_id or source.source_id in seen:
            raise ValueError(f"Missing or duplicate source_id: {source.source_id!r}")
        seen.add(source.source_id)
        if source.audience not in AUDIENCES:
            raise ValueError(f"{source.source_id}: unknown audience {source.audience!r}")
        if source.status not in STATUSES:
            raise ValueError(f"{source.source_id}: unknown status {source.status!r}")
        if source.ingest not in INGEST:
            raise ValueError(f"{source.source_id}: unknown ingest value {source.ingest!r}")
        if source.fmt not in {"pdf", "html", "api", "json"}:
            raise ValueError(f"{source.source_id}: unknown format {source.fmt!r}")
        sources.append(source)
    return sources


def ingestible(sources, *, structured=False, local=False):
    wanted = {"structured"} if structured else {"yes", "local"} if local else {"yes"}
    return [source for source in sources if source.ingest in wanted]
