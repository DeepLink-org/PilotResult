# Standalone derived PPU image for Hy4.1-Flash vLLM serving.
# Base: vendor official PPU SGLang image on SDK 2.2.1, mirrored at SWR (pinned digest).
# Adds: vLLM 0.34.0 PPU + vllm_sail 0.34.0 PPU plugin, transformers PR #50903,
#       pinned Python dependencies, and the Hy4.1-Flash PPU compatibility overlay.
ARG BASE_IMAGE=swr.cn-north-1.myhuaweicloud.com/tuner-ref/ppu-llm@sha256:c152a364848383beb297702d9a47fb01849f5f20abaa407372ad9e3ce6d4d39b
FROM ${BASE_IMAGE}
USER root

# Upstream transformers PR #50903 head (aac86b4686cb8d29465a21ff9fb40c3c08b82098, 5.28.0.dev0).
# Fetched from GitHub at build time and verified by SHA-256; use --network host if the
# build environment's DNS/proxy blocks codeload.github.com from the default bridge.
ADD https://codeload.github.com/huggingface/transformers/tar.gz/aac86b4686cb8d29465a21ff9fb40c3c08b82098 /tmp/transformers-pr50903.tar.gz

RUN echo "90ab0e15bb95caf270390e4912ff14a8c419edd0dc20e015e5456796bfa69104  /tmp/transformers-pr50903.tar.gz" | sha256sum -c - \
 && python3 -m pip install --no-build-isolation --no-cache-dir --no-deps vllm==0.34.0+v0.1.0.ppu2.2.1 \
 && python3 -m pip install --no-cache-dir --no-deps cbor2 depyf==0.20.0 ijson python-json-logger py-cpuinfo watchfiles lm-format-enforcer==0.11.3 prometheus-fastapi-instrumentator oss-harmony model-hosting-container-standards mcp opentelemetry-semantic-conventions-ai opencv-python-headless \
 && python3 -m pip install --no-cache-dir --no-build-isolation "huggingface_hub==2.8.0" "tokenizers==0.23.3" \
 && python3 -m pip install --no-cache-dir --no-deps "kernels==0.19.1" tomlkit \
 && mkdir -p /tmp/tf && tar xzf /tmp/transformers-pr50903.tar.gz -C /tmp/tf --strip-components=1 \
 && python3 -m pip install --no-deps --no-cache-dir --no-build-isolation /tmp/tf \
 && rm -rf /tmp/tf /tmp/transformers-pr50903.tar.gz \
 && python3 -c "import vllm, transformers, kernels; print(vllm.__version__, transformers.__version__, kernels.__version__)"
RUN python3 -m pip install --no-cache-dir --no-deps "openai==3.76.1" "fastapi==0.136.3" "pillow==13.0.0" "requests==2.34.2" "certifi==2026.11.20" "xgrammar==0.2.8" "outlines-core==0.2.14" "llguidance==1.7.6" "lark==1.2.2" "compressed-tensors==0.17.0" "setuptools==80.10.2"
RUN python3 -m pip install --no-cache-dir --no-deps --no-build-isolation vllm_sail==0.34.0+ppu2.2.1
RUN python3 -m pip install --no-cache-dir --no-deps jmespath supervisor
RUN python3 -m pip install --no-cache-dir --no-deps --no-build-isolation jinja2==3.1.6 deep_select==1.0.1 tokenspeed-mla==0.1.2 fastsafetensors astor mcp-types pyjwt sse-starlette
COPY overlay/vllm/. /usr/local/lib/python3.12/site-packages/vllm/
