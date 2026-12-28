"""HY4.1-Flash overlay entry for the audited Kunlun P800 base image.

The audited base image ships Transformers 5.5.3.  This overlay adds the
Transformers 5.27.1 tree (with the HY4.1-Flash model and conversion mappings)
from a staged wheel asset, then installs import-hook callbacks that apply
the small vLLM-Kunlun HY4.1 compatibility patches at runtime.

The 5.27.1 tree is not stored in this repository.  Provide it in any of these
forms (see ../prepare_transformers_asset.py and ../README.md):

* ``hy41_tf527_transformers.zip.b64`` (base64 zip) in ``/inputs/assets/``,
  ``/overlay/`` or next to this file;
* an unpacked tree directory ``tf527_transformers/`` in the same locations.
"""

import base64
import io
import os
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

_ZIP_NAME = "hy41_tf527_transformers.zip.b64"
_DIR_NAME = "tf527_transformers"
_ROOTS = (
    "/inputs/assets/",
    "/overlay/",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ""),
)
_staged = None
for _root in _ROOTS:
    _candidate = os.path.join(_root, _ZIP_NAME)
    if os.path.isfile(_candidate):
        _target = "/tmp/hy41_tf527_" + str(os.getpid())
        if not os.path.isdir(_target):
            with zipfile.ZipFile(io.BytesIO(base64.b64decode(Path(_candidate).read_bytes()))) as _archive:
                _archive.extractall(_target)
        _staged = _target
        break
    _candidate = os.path.join(_root, _DIR_NAME)
    if os.path.isdir(_candidate):
        _staged = _candidate
        break
if _staged is not None:
    if _staged not in sys.path:
        sys.path.insert(0, _staged)
else:
    print(
        "[hy41-overlay] transformers 5.27.1 asset not found (expected "
        f"{_ZIP_NAME} or {_DIR_NAME}/ in /inputs/assets, /overlay or next to sitecustomize.py); "
        "run kunlun-p800/prepare_transformers_asset.py first",
        file=sys.stderr,
    )

import hy41_register

if not getattr(hy41_register, "_installed", False):
    _finder = hy41_register.RegistrationFinder()
    sys.meta_path.insert(0, _finder)
    for _name, _hook in _finder.hooks.items():
        if _name in sys.modules:
            _hook(sys.modules[_name])
    hy41_register._installed = True
