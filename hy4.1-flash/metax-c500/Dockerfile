ARG BASE_IMAGE=swr.cn-north-1.myhuaweicloud.com/tuner-ref/metax-vllm@sha256:326a0ba09611a39b4f342e54fc6dd3f4a8340038ca250ef89c3f12b4acbdadeb
FROM ${BASE_IMAGE}

# HYV4 Flash support: upstream transformers PR #50903 head
# (commit aac86b4686cb8d29465a21ff9fb40c3c08b82098, version 5.28.0.dev0).
# Fetched from GitHub at build time and verified by SHA-256; the build host
# needs network access to codeload.github.com (use --network host if needed).
ENV USE_HUB_KERNELS=NO

ADD https://codeload.github.com/huggingface/transformers/tar.gz/aac86b4686cb8d29465a21ff9fb40c3c08b82098 /tmp/transformers-pr50903.tar.gz
RUN echo "90ab0e15bb95caf270390e4912ff14a8c419edd0dc20e015e5456796bfa69104  /tmp/transformers-pr50903.tar.gz" \
        | sha256sum -c - \
    && mkdir -p /opt/tuner-transformers \
    && tar -xzf /tmp/transformers-pr50903.tar.gz -C /opt/tuner-transformers --strip-components=1 \
    && rm /tmp/transformers-pr50903.tar.gz \
    && /opt/conda/bin/pip install --no-deps --no-build-isolation --force-reinstall /opt/tuner-transformers \
    && /opt/conda/bin/python -c "import transformers; assert transformers.__version__ == '5.28.0.dev0', transformers.__version__" \
    && rm -rf /opt/tuner-transformers
