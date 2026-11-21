"""Structure-aware chunking.

Rules, in order of importance:
  1. A chunk never crosses a heading, so it always has one clear section path.
  2. A numbered or bulleted list is kept whole when it fits: first-aid and treatment steps must not be cut.
  3. A paragraph that introduces a list (ends with ':') stays with that list.
  4. Tables are their own chunks.
  5. Size: aim for TARGET tokens, never exceed MAX (the embedder reads about 256 word pieces).
  6. Overlap is added to the text that is embedded, never to the text shown to the LLM or the user.
"""

import re

from .documents import Chunk, estimate_tokens, normalise_text, sha256_text

TARGET_TOKENS = 150
MAX_TOKENS = 200
MIN_TOKENS = 30
PATH_ITEMS = 2  # heading levels kept in the embedded context
PATH_CHARS = 70
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(text):
    return [s for s in SENTENCE.split(text) if s.strip()]


def _split_long(text, limit):
    """Split text that is over the limit at sentence boundaries; a lone huge sentence is cut at words."""
    pieces, current = [], []
    for sentence in split_sentences(text) or [text]:
        if estimate_tokens(sentence) > limit:
            if current:
                pieces.append(" ".join(current))
                current = []
            words = sentence.split()
            step = max(1, int(limit / 1.6))
            pieces.extend(" ".join(words[i:i + step]) for i in range(0, len(words), step))
            continue
        if current and estimate_tokens(" ".join(current + [sentence])) > limit:
            pieces.append(" ".join(current))
            current = []
        current.append(sentence)
    if current:
        pieces.append(" ".join(current))
    return pieces


def _split_items(text, limit):
    """Split a list at item boundaries (one item per line)."""
    pieces, current = [], []
    for item in text.split("\n"):
        if estimate_tokens(item) > limit:
            if current:
                pieces.append("\n".join(current))
                current = []
            pieces.extend(_split_long(item, limit))
            continue
        if current and estimate_tokens("\n".join(current + [item])) > limit:
            pieces.append("\n".join(current))
            current = []
        current.append(item)
    if current:
        pieces.append("\n".join(current))
    return pieces


def _units(blocks, limit):
    """Turn the content blocks of one section into indivisible units: (kind, text, page)."""
    units = []
    for block in blocks:
        if block.kind == "paragraph":
            if estimate_tokens(block.text) > limit:
                for part in _split_long(block.text, limit):
                    units.append(["paragraph", part, block.page])
            else:
                units.append(["paragraph", block.text, block.page])
        elif block.kind == "list":
            parts = [block.text] if estimate_tokens(block.text) <= limit else _split_items(block.text, limit)
            for part in parts:
                units.append(["list", part, block.page])
        else:  # table
            parts = [block.text] if estimate_tokens(block.text) <= limit else _split_items(block.text, limit)
            for part in parts:
                units.append(["table", part, block.page])
    # Bind an intro paragraph ("...as follows:") to the list that follows it when they fit together.
    bound = []
    for unit in units:
        prev = bound[-1] if bound else None
        if (prev and prev[0] == "paragraph" and prev[1].rstrip().endswith(":") and unit[0] == "list"
                and estimate_tokens(prev[1] + "\n" + unit[1]) <= limit):
            bound[-1] = ["mixed", prev[1] + "\n" + unit[1], prev[2], unit[2]]
        else:
            bound.append(unit + [unit[2]] if len(unit) == 3 else unit)
    return bound


def _section_chunks(path, blocks, *, target, limit, minimum):
    out, current = [], None

    def close():
        nonlocal current
        if current:
            out.append(current)
            current = None

    for unit in _units(blocks, limit):
        kind, text, p0, p1 = unit[0], unit[1], unit[2], unit[3]
        if kind == "table":
            close()
            out.append({"kind": "table", "text": text, "p0": p0, "p1": p1})
            continue
        if current is None:
            current = {"kind": kind, "text": text, "p0": p0, "p1": p1}
            continue
        joined = current["text"] + "\n" + text
        if current["kind"] != "table" and estimate_tokens(current["text"]) < target and estimate_tokens(joined) <= limit:
            current["text"] = joined
            current["p1"] = p1
            current["kind"] = current["kind"] if current["kind"] == kind else "mixed"
        else:
            close()
            current = {"kind": kind, "text": text, "p0": p0, "p1": p1}
    close()
    # Fold a tiny trailing fragment into the previous chunk when it fits.
    merged = []
    for chunk in out:
        if (merged and estimate_tokens(chunk["text"]) < minimum and chunk["kind"] != "table"
                and merged[-1]["kind"] != "table"
                and estimate_tokens(merged[-1]["text"] + "\n" + chunk["text"]) <= limit * 1.15):
            merged[-1]["text"] += "\n" + chunk["text"]
            merged[-1]["p1"] = chunk["p1"]
            merged[-1]["kind"] = "mixed"
        else:
            merged.append(chunk)
    return merged


def chunk_document(document, *, target=TARGET_TOKENS, limit=MAX_TOKENS, minimum=MIN_TOKENS):
    """Chunk one Document (a list of Blocks) into Chunks carrying their section path and pages."""
    sections, stack, current = [], [], []

    def flush():
        if current:
            sections.append((list(stack), list(current)))
            current.clear()

    for block in document.blocks:
        if block.kind == "heading":
            flush()
            level = block.level or 1
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, block.text))
        else:
            current.append(block)
    flush()

    chunks, per_page = [], {}
    for stack_snapshot, blocks in sections:
        path = [title for _, title in stack_snapshot]
        pieces = _section_chunks(path, blocks, target=target, limit=limit, minimum=minimum)
        previous_tail = ""
        pieces = [part for piece in pieces for part in _enforce_limit(piece, limit)]
        for piece in pieces:
            text = normalise_multiline(piece["text"])
            head = " > ".join([document.title] + [_clip(p) for p in path[-PATH_ITEMS:]])
            context = f"{head}\n{previous_tail} {text}".strip() if previous_tail else f"{head}\n{text}"
            page = piece["p0"]
            key = page if page is not None else 0
            per_page[key] = per_page.get(key, 0) + 1
            chunk_id = (f"{document.source_id}-{key:03d}-{per_page[key]:02d}" if page is not None
                        else f"{document.source_id}-w-{len(chunks) + 1:03d}")
            chunks.append(Chunk(
                chunk_id=chunk_id, doc_id=document.doc_id, source_id=document.source_id, text=text,
                embed_text=context, section_path=path, page_start=piece["p0"], page_end=piece["p1"],
                kind=piece["kind"], n_tokens=estimate_tokens(text), audience=document.audience,
                authority=document.authority, status=document.status, language=document.language,
                text_sha256=sha256_text(text), source_name=document.title, source_url=document.url,
                published=document.published, licence_status=document.licence_status,
            ))
            sentences = split_sentences(text) if piece["kind"] == "paragraph" else []
            previous_tail = sentences[-1] if sentences and estimate_tokens(sentences[-1]) < 45 else ""
    return chunks


def normalise_multiline(text):
    return "\n".join(normalise_text(line) for line in text.split("\n") if line.strip())


def _clip(text, limit=PATH_CHARS):
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _enforce_limit(piece, limit):
    """Last line of defence: no chunk may exceed the limit, whatever the layout produced."""
    if estimate_tokens(piece["text"]) <= limit * 1.1:
        return [piece]
    parts = _split_items(piece["text"], limit) if "\n" in piece["text"] else _split_long(piece["text"], limit)
    return [{**piece, "text": part} for part in parts]
