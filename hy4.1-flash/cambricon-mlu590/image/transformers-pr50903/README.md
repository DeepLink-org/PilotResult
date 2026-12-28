# transformers PR #50903 source recipe

- Upstream: `https://github.com/huggingface/transformers`
- Pull request: `https://github.com/huggingface/transformers/pull/50903`
- Pinned head commit: `aac86b4686cb8d29465a21ff9fb40c3c08b82098`
- Version: `5.28.0.dev0`
- License: Apache-2.0
- Purpose: supplies `HYV4FlashConfig`, `HYV4FlashForConditionalGeneration`
  and the `hy_v4_flash` config/model implementation used by the checkpoint.
  The checkpoint README requires this PR head until the implementation merges
  into a released transformers version.

The derived image installs this commit's checkout with `pip install --no-deps
--no-build-isolation`. The verified local image carried the same
`transformers 5.28.0.dev0` source tree (1925-line
`models/hy_v4_flash/modeling_hy_v4_flash.py`). The upstream repository is not
copied into this archive; the Dockerfile fetches the pinned commit archive.
