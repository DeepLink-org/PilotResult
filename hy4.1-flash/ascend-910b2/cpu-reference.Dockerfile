ARG BASE_IMAGE=quay.nju.edu.cn/ascend/vllm-ascend:v0.35.0rc1
FROM ${BASE_IMAGE}

# Upstream transformers PR #50903 head aac86b4686cb8d29465a21ff9fb40c3c08b82098
# (HYV4FlashForConditionalGeneration, version 5.28.0.dev0) for the isolated
# CPU BF16 reference only. The target image remains the unmodified vendor image.
# The source tarball is fetched from GitHub at build time and verified by
# SHA-256; it is not stored in this repository.
ENV USE_HUB_KERNELS=NO
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1

ADD https://codeload.github.com/huggingface/transformers/tar.gz/aac86b4686cb8d29465a21ff9fb40c3c08b82098 /tmp/transformers-pr50903.tar.gz
RUN echo "90ab0e15bb95caf270390e4912ff14a8c419edd0dc20e015e5456796bfa69104  /tmp/transformers-pr50903.tar.gz" \
        | sha256sum -c - \
    && mkdir -p /opt/tuner-transformers \
    && tar -xzf /tmp/transformers-pr50903.tar.gz -C /opt/tuner-transformers --strip-components=1 \
    && rm /tmp/transformers-pr50903.tar.gz \
    && /usr/local/python3.12.13/bin/pip install --no-deps --no-build-isolation --force-reinstall /opt/tuner-transformers \
    && /usr/local/python3.12.13/bin/python -c "import transformers; print(transformers.__version__); assert transformers.__version__ == '5.28.0.dev0', transformers.__version__"
