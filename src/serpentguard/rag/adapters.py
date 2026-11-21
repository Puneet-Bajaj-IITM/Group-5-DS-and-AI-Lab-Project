"""Source adapters: turn a raw PDF or HTML file into a list of Blocks."""

import re
import shutil
import subprocess
from collections import Counter

from bs4 import BeautifulSoup

from .documents import Block, normalise_text

NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+){0,4})[.)]?\s+([A-Z][^\n]{2,110})$")
CHAPTER_HEADING = re.compile(r"^(chapter|annex|annexure|appendix|section)\s+[\dIVXA-Z]+[.:]?\s*.{0,100}$", re.I)
LIST_ITEM = re.compile(r"^\s*(?:[-*•●▪–]|\(?\d{1,2}[.)]|\(?[a-z][.)]|\([ivx]+\))\s+\S")
SENTENCE_END = re.compile(r"[.!?:;)\]\"']\s*$")
TOC_ENTRY = re.compile(r"\s\.{0,}\s*\d{1,3}$")
TABLE_ROW = re.compile(r"\S(?: {3,}|\t)\S.*(?: {3,}|\t)\S")


def pdftotext_pages(path, mode="layout"):
    """Return one text string per page, using poppler's pdftotext (mode: layout or raw reading order)."""
    exe = shutil.which("pdftotext")
    if not exe:
        raise RuntimeError("pdftotext (poppler) is required to ingest PDFs")
    out = subprocess.run([exe, f"-{mode}", "-enc", "UTF-8", "-eol", "unix", str(path), "-"],
                         check=True, capture_output=True).stdout.decode("utf-8", "replace")
    # Unmapped bullet glyphs decode to U+FFFD: keep a bullet at a line start, drop the rest.
    out = re.sub(r"(?m)^(\s*)�\s*", r"\1• ", out).replace("�", "")
    pages = out.split("\f")
    if pages and not pages[-1].strip():
        pages.pop()
    return pages


def _shape(line):
    return re.sub(r"\d+", "#", line.strip().lower())


def strip_running_headers(pages, *, edge=3, share=0.25):
    """Drop lines that repeat at the top or bottom of many pages (running heads, page numbers)."""
    if len(pages) < 6:
        return pages
    counts = Counter()
    for page in pages:
        lines = [line for line in page.split("\n") if line.strip()]
        for line in set(map(_shape, lines[:edge] + lines[-edge:])):
            counts[line] += 1
    banned = {shape for shape, n in counts.items() if n >= max(3, share * len(pages)) and len(shape) < 90}
    cleaned = []
    for page in pages:
        lines = page.split("\n")
        keep = [i for i, line in enumerate(lines) if line.strip()]
        edges = set(keep[:edge] + keep[-edge:])
        cleaned.append("\n".join(
            "" if (i in edges and _shape(line) in banned) or re.fullmatch(r"\s*[-–]?\s*\d{1,3}\s*[-–]?\s*", line) else line
            for i, line in enumerate(lines)
        ))
    return cleaned


def _wordlike(text):
    """True when most tokens look like real words, which rejects cover-page and overprint garbage."""
    tokens = [t for t in re.findall(r"[A-Za-z]+", text)]
    if not tokens:
        return False
    return sum(len(t) >= 3 for t in tokens) / len(tokens) >= 0.7 and max(map(len, tokens)) <= 20


SPECIES_TITLE = re.compile(r"^\d{1,2}[.)]\s+[A-Z][\w' -]{2,40}\s*\([A-Z][a-z]+ [a-z]+\)\s*$")


def _heading_level(line, next_blank):
    stripped = line.strip()
    if SPECIES_TITLE.match(stripped):  # "4. Common Krait (Bungarus caeruleus)" starts a species profile
        return 1
    if not _wordlike(stripped) or sum(c.isalpha() for c in stripped) < 0.75 * len(stripped.replace(" ", "")):
        return 0
    if len(stripped) < 3 or len(stripped) > 110 or not next_blank:
        return 0
    match = NUMBERED_HEADING.match(stripped)
    if match and not SENTENCE_END.search(stripped) and len(stripped.split()) <= 14:
        return min(4, match.group(1).count(".") + 1)
    if CHAPTER_HEADING.match(stripped) and len(stripped.split()) <= 14:
        return 1
    letters = [c for c in stripped if c.isalpha()]
    if (len(letters) >= 4 and all(c.isupper() for c in letters) and len(stripped.split()) <= 12
            and not SENTENCE_END.search(stripped)):
        return 2
    return 0


def _flush(paragraph, blocks, page):
    text = normalise_text(" ".join(paragraph))
    if text and (len(text) < 60 or _wordlike(text)) and "�" not in text:
        blocks.append(Block("paragraph", text, page))
    paragraph.clear()


def table_row_count(text):
    return sum(1 for line in text.split("\n") if TABLE_ROW.search(line.rstrip()) and not LIST_ITEM.match(line))


def parse_page_text(text, page, blocks, *, tables=True):
    lines = text.split("\n")
    paragraph, items = [], []
    for index, line in enumerate(lines):
        stripped = line.strip()
        nxt_blank = index + 1 >= len(lines) or not lines[index + 1].strip()
        if not stripped:
            _flush(paragraph, blocks, page)
            if items:
                blocks.append(Block("list", "\n".join(items), page))
                items = []
            continue
        if tables and TABLE_ROW.search(line.rstrip()) and not LIST_ITEM.match(line):
            _flush(paragraph, blocks, page)
            if items:
                blocks.append(Block("list", "\n".join(items), page))
                items = []
            row = normalise_text(re.sub(r" {3,}", " | ", stripped))
            if blocks and blocks[-1].kind == "table" and blocks[-1].page == page:
                blocks[-1].text += "\n" + row
            else:
                blocks.append(Block("table", row, page))
            continue
        level = _heading_level(line, nxt_blank)
        if level and not paragraph and not items:
            if TOC_ENTRY.search(stripped):  # table-of-contents line: a heading followed by its page number
                continue
            blocks.append(Block("heading", normalise_text(stripped), page, level))
            continue
        if LIST_ITEM.match(line):
            _flush(paragraph, blocks, page)
            items.append(normalise_text(stripped))
        elif items and (line.startswith("   ") or not SENTENCE_END.search(items[-1])):
            items[-1] += " " + normalise_text(stripped)  # wrapped continuation of a list item
        else:
            if items:
                blocks.append(Block("list", "\n".join(items), page))
                items = []
            paragraph.append(stripped)
    _flush(paragraph, blocks, page)
    if items:
        blocks.append(Block("list", "\n".join(items), page))


def merge_page_breaks(blocks):
    """Rejoin a paragraph that a page break cut in half."""
    merged = []
    for block in blocks:
        prev = merged[-1] if merged else None
        if (prev and block.kind == "paragraph" and prev.kind == "paragraph"
                and prev.page is not None and block.page == prev.page + 1
                and not SENTENCE_END.search(prev.text) and block.text[:1].islower()):
            prev.text = normalise_text(prev.text + " " + block.text)
            continue
        merged.append(block)
    return merged


TABLE_PAGE_ROWS = 4


def parse_pdf(path):
    """Layout mode keeps headings and lists intact; pages that are mostly table or multi-column text are
    re-read in reading order instead, because layout mode interleaves their columns mid-sentence."""
    layout = strip_running_headers(pdftotext_pages(path))
    raw = None
    blocks = []
    for number, text in enumerate(layout, 1):
        if table_row_count(text) >= TABLE_PAGE_ROWS:
            if raw is None:
                raw = strip_running_headers(pdftotext_pages(path, "raw"))
            if number <= len(raw):
                parse_page_text(raw[number - 1], number, blocks, tables=False)
                continue
        parse_page_text(text, number, blocks)
    return merge_page_breaks(blocks)


def parse_html(path):
    html = open(path, encoding="utf-8", errors="replace").read()
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "form", "aside", "svg", "button"]):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    blocks, seen = [], set()
    for node in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "table"]):
        text = normalise_text(node.get_text(" ", strip=True))
        if len(text) < 3 or text in seen:
            continue
        seen.add(text)
        if node.name[0] == "h" and node.name != "hr":
            blocks.append(Block("heading", text, None, int(node.name[1])))
        elif node.name == "li":
            if blocks and blocks[-1].kind == "list":
                blocks[-1].text += "\n" + text
            else:
                blocks.append(Block("list", text))
        elif node.name == "table":
            blocks.append(Block("table", text))
        elif node.find_parent("li") is None and node.find_parent("table") is None:
            blocks.append(Block("paragraph", text))
    return [b for b in blocks if not _boilerplate(b.text)]


BOILERPLATE = re.compile(
    r"^(skip to main content|share|print|download|cookie|accept (all )?cookies|privacy|terms of use|"
    r"copyright|subscribe|follow us|read more|learn more)\b", re.I)


def _boilerplate(text):
    return len(text) < 40 and bool(BOILERPLATE.match(text))
