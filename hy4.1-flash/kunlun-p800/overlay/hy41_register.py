"""Import-hook registration for HY4.1-Flash vLLM-Kunlun runtime patches."""

import sys


def _hook_transformers_utils_config(module):
    import hy41_runtime

    hy41_runtime.patch_transformers_utils_config(module)


def _hook_config_model(module):
    import hy41_runtime

    hy41_runtime.patch_config_model(module)


def _hook_kunlun_embedding(module):
    import hy41_runtime

    hy41_runtime.patch_kunlun_embedding(module)


def _hook_rms_norm_fuser(module):
    import hy41_runtime

    hy41_runtime.patch_rms_norm_fuser(module)


def _hook_base(module):
    import hy41_runtime

    hy41_runtime.patch_base(module)


def _hook_moe(module):
    import hy41_runtime

    hy41_runtime.patch_moe(module)


def _hook_transformers_pkg(module):
    import hy41_runtime

    hy41_runtime.patch_transformers_pkg(module)


class _AfterImport:
    def __init__(self, loader, hook):
        self._loader = loader
        self._hook = hook

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def exec_module(self, module):
        self._loader.exec_module(module)
        self._hook(sys.modules[module.__name__])


class RegistrationFinder:
    def __init__(self):
        self.hooks = {
            "vllm.transformers_utils.config": _hook_transformers_utils_config,
            "vllm.config.model": _hook_config_model,
            "vllm_kunlun.ops.vocab_parallel_embedding": _hook_kunlun_embedding,
            "vllm.model_executor.models.transformers.fusers.rms_norm": _hook_rms_norm_fuser,
            "vllm.model_executor.models.transformers.base": _hook_base,
            "vllm.model_executor.models.transformers.moe": _hook_moe,
            "vllm.model_executor.models.transformers": _hook_transformers_pkg,
        }

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.hooks:
            return None
        for finder in tuple(sys.meta_path):
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                spec.loader = _AfterImport(spec.loader, self.hooks[fullname])
                return spec
        return None
