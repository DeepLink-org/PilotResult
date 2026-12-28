ARG BASE_IMAGE=swr.cn-north-1.myhuaweicloud.com/tuner-ref/cambricon-pytorch@sha256:ddf2c9396b5e697c0151e6918a0f04fbdf7f3f4bf3a759978cb7b59fe623aeea
FROM ${BASE_IMAGE}

# The vendor base entrypoint writes /etc/motd under set -e and aborts
# read-only evaluation containers; start the supplied command directly.
ENTRYPOINT []

# transformers PR #50903 requires Python >= 3.11 while the vendor base ships
# Python 3.10. Provision the pinned standalone CPython 3.12.16 runtime.
ADD https://github.com/astral-sh/python-build-standalone/releases/download/20261201/cpython-3.12.16+20261201-x86_64-unknown-linux-gnu-install_only.tar.gz /tmp/python.tar.gz
RUN mkdir -p /opt/tuner-cpython312 \
    && tar -xzf /tmp/python.tar.gz -C /opt/tuner-cpython312 --strip-components=1 \
    && rm /tmp/python.tar.gz \
    && /opt/tuner-cpython312/bin/python3 -m venv /opt/tuner-python312

ENV PATH=/opt/tuner-python312/bin:/usr/local/neuware/bin:/usr/local/openmpi/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ENV MAX_JOBS=16 CMAKE_BUILD_PARALLEL_LEVEL=16 BUILD_TEST=OFF
ENV TORCH_DEVICE_BACKEND_AUTOLOAD=0

# CPU PyTorch 2.6.0 and build tools for the vendored torch_mlu source tree,
# then build/install torch_mlu 1.26.1 against Python 3.12 and torch 2.6.0.
RUN python3 -m pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        'torch==2.6.0+cpu' \
    && python3 -m pip install --no-cache-dir \
        'setuptools==75.8.0' wheel 'cmake<4' ninja pyyaml packaging 'numpy==1.26.4'
WORKDIR /torch/src/torch_mlu
RUN python3 setup.py bdist_wheel \
    && python3 -m pip install --no-cache-dir --no-deps dist/*.whl

# Upstream transformers PR #50903 head (commit
# aac86b4686cb8d29465a21ff9fb40c3c08b82098, version 5.28.0.dev0) provides
# HYV4FlashConfig / HYV4FlashForConditionalGeneration; see
# image/transformers-pr50903/README.md for the pinned provenance.
RUN python3 -m pip install --no-cache-dir \
        'huggingface-hub==2.6.0' 'tokenizers==0.23.3' 'safetensors==0.8.0' \
        'kernels==0.19.1' 'pandas==2.2.3' 'Jinja2==3.1.6' 'PyYAML==6.0.4' \
        'regex==2026.12.6' 'tqdm==4.70.1' 'filelock==4.3.3'
ADD https://codeload.github.com/huggingface/transformers/tar.gz/aac86b4686cb8d29465a21ff9fb40c3c08b82098 /tmp/transformers-pr50903.tar.gz
RUN mkdir -p /opt/tuner-transformers \
    && tar -xzf /tmp/transformers-pr50903.tar.gz -C /opt/tuner-transformers --strip-components=1 \
    && rm /tmp/transformers-pr50903.tar.gz \
    && python3 -m pip install --no-cache-dir --no-deps --no-build-isolation --force-reinstall /opt/tuner-transformers

# The overlay runtime uses plain PyTorch eager execution, not hub kernels.
ENV USE_HUB_KERNELS=NO

# Build sanity check: the image must import the vendor MLU runtime and the
# HYV4Flash model class without touching a device.
RUN python3 -c "import torch, torch_mlu, transformers; assert transformers.__version__ == '5.28.0.dev0'; from transformers import HYV4FlashConfig, HYV4FlashForConditionalGeneration; print(torch.__version__, torch_mlu.__version__, transformers.__version__)"
