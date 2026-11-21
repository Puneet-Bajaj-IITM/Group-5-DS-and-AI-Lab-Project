"""Common shapes every source is normalised into: Document -> Block -> Chunk."""

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field


@dataclass
class Block:
    kind: str  # heading | paragraph | list | table
    text: str
    page: int | None = None
    level: int = 0  # heading depth, 1 = top


@dataclass
class Document:
    doc_id: str
    source_id: str
    title: str
    organization: str
    url: str
    fmt: str
    audience: str
    authority: str
    status: str
    language: str
    published: str
    licence_status: str
    retrieved_at_utc: str
    sha256: str
    blocks: list = field(default_factory=list)

    def to_json(self):
        data = asdict(self)
        return data


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source_id: str
    text: str  # what the user and the LLM see
    embed_text: str  # heading path + text, used only for retrieval
    section_path: list
    page_start: int | None
    page_end: int | None
    kind: str  # paragraph | list | table | mixed
    n_tokens: int
    audience: str = "public"
    authority: str = ""
    status: str = "current"
    language: str = "en"
    topics: list = field(default_factory=list)
    risk_flags: list = field(default_factory=list)
    species_ids: list = field(default_factory=list)
    species_match: list = field(default_factory=list)
    geo_country: str = "IN"
    text_sha256: str = ""
    source_name: str = ""
    source_url: str = ""
    published: str = ""
    licence_status: str = ""

    def to_json(self):
        return asdict(self)


def normalise_text(text):
    """NFC, unify quotes and dashes, fix soft hyphens and runs of whitespace. Never changes meaning."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("­", "").replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"').replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def estimate_tokens(text):
    """Cheap, model-independent token estimate. Measured on this corpus, MiniLM word pieces run about
    1.46 per word (p90 1.8), so 1.6 keeps almost every chunk under the 256-piece limit."""
    # The character term catches text with few spaces (tables, codes), where word counts undercount pieces.
    return max(1, round(len(text.split()) * 1.6), round(len(text) / 4.2))


def sha256_text(text):
    return hashlib.sha256(normalise_text(text).lower().encode("utf-8")).hexdigest()


def write_jsonl(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        for item in items:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]
