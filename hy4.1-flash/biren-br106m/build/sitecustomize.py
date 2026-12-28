import os
import typing

if not hasattr(typing, "Unpack"):
    import typing_extensions as _te

    typing.Unpack = _te.Unpack

if not os.environ.get("USE_HUB_KERNELS"):
    os.environ["USE_HUB_KERNELS"] = "NO"

try:
    import huggingface_hub

    if not hasattr(huggingface_hub, "ResolvedRevision"):
        huggingface_hub.ResolvedRevision = str
except Exception:
    pass
