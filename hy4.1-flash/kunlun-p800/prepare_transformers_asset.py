#!/usr/bin/env python3
"""Rebuild overlay/hy41_tf527_transformers.zip.b64 for the Kunlun P800 overlay.

The runtime overlay (overlay/sitecustomize.py) expects a base64-encoded zip named
``hy41_tf527_transformers.zip.b64`` containing a Transformers 5.27.1 tree with the
HY4.1-Flash model package and registration patches applied.  That asset is not
stored in this repository to keep it small; regenerate it before running the
overlay:

    pip download --no-deps transformers==5.27.1 -d /tmp/tf527
    python3 prepare_transformers_asset.py --wheel /tmp/tf527/transformers-5.27.1-py3-none-any.whl

or let the script download the pinned wheel itself (needs access to PyPI):

    python3 prepare_transformers_asset.py

The output is written to ``overlay/hy41_tf527_transformers.zip.b64``.  The old
bundle had SHA-256 a79c4b3b6b7a7bc3220c34754a2185c6043fcb1fe89d5fce2e158235c4fda8c7
(content-wise this is the same tree; zip metadata/compression may differ).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import pathlib
import sys
import urllib.request
import zipfile

WHEEL_FILENAME = "transformers-5.27.1-py3-none-any.whl"
WHEEL_SHA256 = "fa82934c056b7cbec8f5db14b2a9ed6ea80ca9e61594f35e434ce208ed5f3ca8"
WHEEL_URL = (
    "https://files.pythonhosted.org/packages/07/b3/"
    "ddfec4c96dec0665e71b5d3df9137959e934888d392fa491532b90e8ba12/" + WHEEL_FILENAME
)
HERE = pathlib.Path(__file__).resolve().parent
PATCH_DIR = HERE / "transformers-patch"
OUT_PATH = HERE / "overlay" / "hy41_tf527_transformers.zip.b64"


def fetch_wheel(dest: pathlib.Path) -> pathlib.Path:
    target = dest / WHEEL_FILENAME
    if not target.is_file():
        print(f"downloading {WHEEL_URL}")
        with urllib.request.urlopen(WHEEL_URL, timeout=60) as resp:
            target.write_bytes(resp.read())
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != WHEEL_SHA256:
        raise SystemExit(f"wheel sha256 mismatch: {digest} != {WHEEL_SHA256}")
    return target


def build(wheel: pathlib.Path, out: pathlib.Path) -> None:
    contents: dict[str, bytes] = {}
    with zipfile.ZipFile(wheel) as zf:
        for name in zf.namelist():
            contents[name] = zf.read(name)
    patched = 0
    for path in sorted(PATCH_DIR.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(PATCH_DIR).as_posix()
        contents[rel] = path.read_bytes()
        patched += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in sorted(contents, key=lambda n: (0 if n.startswith("transformers/") else 1, n)):
            zf.writestr(name, contents[name])
    payload = buf.getvalue()
    out.write_bytes(base64.b64encode(payload))
    print(
        f"wrote {out} ({out.stat().st_size} bytes, {patched} patched files, "
        f"zip sha256 {hashlib.sha256(payload).hexdigest()})"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wheel", type=pathlib.Path, help="local transformers 5.27.1 wheel")
    parser.add_argument("--cache-dir", type=pathlib.Path, default=pathlib.Path("/tmp/tf527"))
    parser.add_argument("--out", type=pathlib.Path, default=OUT_PATH)
    args = parser.parse_args(argv)
    if args.wheel is not None:
        digest = hashlib.sha256(args.wheel.read_bytes()).hexdigest()
        if digest != WHEEL_SHA256:
            raise SystemExit(f"wheel sha256 mismatch: {digest} != {WHEEL_SHA256}")
        wheel = args.wheel
    else:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        wheel = fetch_wheel(args.cache_dir)
    build(wheel, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
