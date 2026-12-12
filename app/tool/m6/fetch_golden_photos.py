"""Downloads the golden photos on this computer (SHA-1 checked), for phones without internet.

    python3 tool/m6/fetch_golden_photos.py [OUT_DIR]        # default build/golden_photos
    adb push build/golden_photos /data/local/tmp/golden_photos     (Git Bash: MSYS_NO_PATHCONV=1)
then pass --dart-define=GOLDEN_PHOTO_DIR=/data/local/tmp/golden_photos to the integration tests.
"""
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

app = Path(__file__).resolve().parents[2]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else app / "build" / "golden_photos"
out.mkdir(parents=True, exist_ok=True)
spec = json.loads((app / "test/golden/golden_photos.json").read_text())
for p in spec["photos"]:
    path = out / f"{p['photo_id']}.jpg"
    if not path.exists():
        req = urllib.request.Request(p["url"], headers={"User-Agent": "SerpentGuard-test/0.1 (student research app)"})
        for attempt in range(6):  # the sources drop connections now and then
            try:
                path.write_bytes(urllib.request.urlopen(req, timeout=60).read())
                break
            except OSError as e:
                if attempt == 5:
                    raise
                print("retry", p["photo_id"], e)
                time.sleep(3)
    got = hashlib.sha1(path.read_bytes()).hexdigest()
    if got != p["sha1"]:
        path.unlink()
        sys.exit(f"{p['photo_id']}: SHA-1 {got} is not {p['sha1']}")
    print(path.name, path.stat().st_size)
