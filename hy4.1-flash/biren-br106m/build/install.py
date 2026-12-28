import glob
import os
import shutil
import subprocess
import zipfile

ov = "/opt/hy41-stack"
os.makedirs(ov)
with zipfile.ZipFile("/opt/hy41-build/w310/transformers-5.27.1-py3-none-any.whl") as z:
    z.extractall(ov)
wheels = [
    w
    for w in glob.glob("/opt/hy41-build/w310/*.whl")
    if any(
        k in w
        for k in (
            "huggingface_hub-1.31",
            "tokenizers-0.23.3",
            "safetensors-0.8.0",
            "click-8.5.1",
            "hf_xet",
        )
    )
]
subprocess.run(
    [
        "/usr/bin/python3",
        "-m",
        "pip",
        "install",
        "--quiet",
        "--no-index",
        "--no-deps",
        "--target",
        ov,
        *wheels,
    ],
    check=True,
)
dst = ov + "/transformers/models/hy_v4_flash"
if os.path.isdir(dst):
    shutil.rmtree(dst)
shutil.copytree("/opt/hy41-build/hy_v4_flash", dst)
for rel in (
    "transformers/conversion_mapping.py",
    "transformers/core_model_loading.py",
    "transformers/models/auto/auto_mappings.py",
    "transformers/models/auto/modeling_auto.py",
):
    src = os.path.join("/opt/hy41-build/transformers", rel[len("transformers/") :])
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(ov, rel))
tbl = ov + "/transformers/dependency_versions_table.py"
s = open(tbl).read()
s = s.replace('"python": "python>=3.11.0"', '"python": "python>=3.10.0"')
s = s.replace(
    '"huggingface-hub": "huggingface-hub>=2.4.0,<3.0"',
    '"huggingface-hub": "huggingface-hub>=1.31.0,<3.0"',
)
open(tbl, "w").write(s)
os.makedirs(ov + "/transformers/integrations", exist_ok=True)
shutil.copy2(
    "/opt/hy41-build/latent_attention.py",
    ov + "/transformers/integrations/latent_attention.py",
)
shutil.copy2("/opt/hy41-build/sitecustomize.py", ov + "/sitecustomize.py")
shutil.rmtree("/opt/hy41-build")
