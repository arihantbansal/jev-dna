"""Verify (and if needed restore) the two challenge images in assets/.

The images are committed, so a fresh clone needs nothing. This script checks their SHA-256
and, if one is missing or altered, restores it from a local directory or a base URL:

    uv run python scripts/fetch_assets.py                       # verify only
    uv run python scripts/fetch_assets.py --from ~/Downloads    # copy from a folder
    uv run python scripts/fetch_assets.py --url-base https://example.com/jev/
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
EXPECTED = {
    "challenge.jpg": "2b374ae7a68eebcf6bbe798e197581b2d5b959a2c551b59e192a7306f60dc56b",
    "typesafe_logo.png": "7d09b5ea66393d036f39d2a2533bc8d8214717f18cb025fd67f7fdb0e9df07bb",
}


def sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--from", dest="src_dir", type=Path, help="directory containing the original files")
    src.add_argument("--url-base", help="URL prefix the file names are appended to")
    args = ap.parse_args()
    ASSETS.mkdir(exist_ok=True)
    bad = 0
    for name, digest in EXPECTED.items():
        dest = ASSETS / name
        if sha256(dest) != digest:
            if args.src_dir:
                shutil.copyfile(args.src_dir.expanduser() / name, dest)
            elif args.url_base:
                with urllib.request.urlopen(args.url_base.rstrip("/") + "/" + name, timeout=30) as r:
                    dest.write_bytes(r.read())
        ok = sha256(dest) == digest
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {name}" + ("" if ok else "  (missing or checksum mismatch: pass --from DIR or --url-base URL)"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
