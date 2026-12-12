"""Download raw sources once, keep their bytes immutable, and record a hash for each."""

import hashlib
import json
import time
from datetime import datetime, timezone

import requests

from . import RAW_DIR
from .registry import ingestible, load_sources

# A generic client name on purpose: no personal or project details go to third-party servers.
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; research-corpus-builder/0.1)",
    "Accept": "text/html,application/pdf,*/*;q=0.8",
}
EXTENSION = {"pdf": ".pdf", "html": ".html"}


def raw_path(source):
    return RAW_DIR / source.source_id / f"raw{EXTENSION[source.fmt]}"


def manifest_path(source):
    return RAW_DIR / source.source_id / "manifest.json"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_source(source, *, force=False, session=None, timeout=60):
    """Fetch one source. Returns its manifest dict; failures are recorded, never raised."""
    path, manifest = raw_path(source), manifest_path(source)
    if path.exists() and manifest.exists() and not force:
        return json.loads(manifest.read_text(encoding="utf-8"))
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"source_id": source.source_id, "url": source.url,
              "retrieved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    try:
        response = (session or requests).get(source.url, headers=HEADERS, timeout=timeout, allow_redirects=True)
        record["http_status"] = response.status_code
        record["content_type"] = response.headers.get("Content-Type", "")
        if response.status_code != 200 or not response.content:
            record["ok"] = False
            record["error"] = f"HTTP {response.status_code}"
        elif source.fmt == "pdf" and not response.content.startswith(b"%PDF"):
            record["ok"] = False
            record["error"] = "Response is not a PDF"
        else:
            path.write_bytes(response.content)
            record.update(ok=True, bytes=len(response.content), sha256=sha256_file(path))
    except requests.RequestException as error:
        record.update(ok=False, error=type(error).__name__)
    manifest.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def fetch_all(*, force=False, delay=1.0):
    results = []
    with requests.Session() as session:
        for source in ingestible(load_sources()):
            results.append(fetch_source(source, force=force, session=session))
            time.sleep(delay)
    return results


if __name__ == "__main__":
    for item in fetch_all():
        status = "ok " if item["ok"] else "FAIL"
        print(status, item["source_id"], item.get("bytes", item.get("error")))
