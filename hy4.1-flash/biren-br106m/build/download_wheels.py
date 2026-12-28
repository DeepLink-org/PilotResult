#!/usr/bin/env python3
"""Download the pinned wheels needed by build/Dockerfile (``COPY w310 ...``).

The wheels are not stored in this repository (24 MB). Run this once before
``docker build``; every file is verified against ``WHEELS.sha256``:

    python3 download_wheels.py --out w310

Offline alternative: copy the wheels from a PyPI mirror or from a machine that
already built the image; filenames and SHA-256 must match ``WHEELS.sha256``
(``requirements-w310.txt`` lists the same set in pip format).
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent

# SHA-256-verified files.pythonhosted.org URLs (all 12 are on PyPI).
URLS = {
    "anyio-4.16.0-py3-none-any.whl": (
        "https://files.pythonhosted.org/packages/a9/16/7757fb84c819accc7d7e9af5291b261e4abb8627ee040f99e7d35ef2457a/"
        "anyio-4.16.0-py3-none-any.whl"
    ),
    "certifi-2026.11.20-py3-none-any.whl": (
        "https://files.pythonhosted.org/packages/6d/39/5eec3296860b94ac20bb8ed807725b88f6adfab3f343df592afd975f5f86/"
        "certifi-2026.11.20-py3-none-any.whl"
    ),
    "click-8.5.1-py3-none-any.whl": (
        "https://files.pythonhosted.org/packages/31/7d/164b7ffc8624fe9efb4221bf9af485d5c1e41b9ae118045d2b6dc5457d8b/"
        "click-8.5.1-py3-none-any.whl"
    ),
    "h11-0.16.0-py3-none-any.whl": (
        "https://files.pythonhosted.org/packages/04/4b/29cac41a4d98d144bf5f6d33995617b185d14b22401f75ca86f384e87ff1/"
        "h11-0.16.0-py3-none-any.whl"
    ),
    "hf_xet-1.8.2-cp38-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl": (
        "https://files.pythonhosted.org/packages/5c/10/512cf2d89ed1c9bd559ad6d7c44ef79f956d0ef44cb3817977244c201332/"
        "hf_xet-1.8.2-cp38-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
    ),
    "httpcore-1.0.9-py3-none-any.whl": (
        "https://files.pythonhosted.org/packages/7e/f5/f66802a942d491edb555dd61e3a9961140fd64c90bce1eafd741609d334d/"
        "httpcore-1.0.9-py3-none-any.whl"
    ),
    "httpx-0.28.1-py3-none-any.whl": (
        "https://files.pythonhosted.org/packages/2a/39/e50c7c3a983047577ee07d2a9e53faf5a69493943ec3f6a384bdc792deb2/"
        "httpx-0.28.1-py3-none-any.whl"
    ),
    "huggingface_hub-1.31.0-py3-none-any.whl": (
        "https://files.pythonhosted.org/packages/c3/7f/3f886a625043b77312b80da2f2bf00b5ecbf5a73061af1aa0259cd258c9d/"
        "huggingface_hub-1.31.0-py3-none-any.whl"
    ),
    "idna-3.22-py3-none-any.whl": (
        "https://files.pythonhosted.org/packages/30/a7/caf58945e4b58d65a2e1600a58874c054186ed409c4ea39de423a0862dcb/"
        "idna-3.22-py3-none-any.whl"
    ),
    "safetensors-0.8.0-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": (
        "https://files.pythonhosted.org/packages/28/50/f203ff3a3ddfe19308efc83c5a3a29ed02bf786732ec35e68bf9162f3365/"
        "safetensors-0.8.0-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
    ),
    "tokenizers-0.23.3-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": (
        "https://files.pythonhosted.org/packages/3a/40/6706b82693715581457c6d5423eaa7faae576bb0526c5738a57085eb4449/"
        "tokenizers-0.23.3-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
    ),
    "transformers-5.27.1-py3-none-any.whl": (
        "https://files.pythonhosted.org/packages/07/b3/ddfec4c96dec0665e71b5d3df9137959e934888d392fa491532b90e8ba12/"
        "transformers-5.27.1-py3-none-any.whl"
    ),
}


def expected_hashes() -> dict[str, str]:
    out = {}
    for line in (HERE / "WHEELS.sha256").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, name = line.split(None, 1)
        out[name.strip()] = digest
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=HERE / "w310")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, digest in sorted(expected_hashes().items()):
        target = args.out / name
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
            print(f"ok      {name}")
            continue
        if name not in URLS:
            raise SystemExit(f"no URL recorded for {name}")
        print(f"fetch   {name}")
        with urllib.request.urlopen(URLS[name], timeout=120) as resp:
            target.write_bytes(resp.read())
        got = hashlib.sha256(target.read_bytes()).hexdigest()
        if got != digest:
            target.unlink()
            raise SystemExit(f"sha256 mismatch for {name}: {got} != {digest}")
        print(f"ok      {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
