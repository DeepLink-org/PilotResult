"""Import hooks for HY4.1-Flash vLLM runtime patches."""

import sys


def _hook_transformers_config(module):
    import hy41_runtime

    hy41_runtime.patch_transformers_config(module)


def _hook_model_config(module):
    import hy41_runtime

    hy41_runtime.patch_model_config(module)


def _hook_arch_convertor(module):
    import hy41_runtime

    hy41_runtime.patch_arch_convertor(module)


def _hook_base(module):
    import hy41_runtime

    hy41_runtime.patch_base(module)


def _hook_moe(module):
    import hy41_runtime

    hy41_runtime.patch_moe(module)


def _hook_transformers_models(module):
    import hy41_runtime

    hy41_runtime.patch_transformers_models(module)


def _hook_completion_renderer(module):
    import hy41_runtime

    hy41_runtime.patch_completion_renderer(module)


def _hook_hy_modeling(module):
    import hy41_runtime

    hy41_runtime.patch_hy_modeling(module)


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
            "transformers.modeling_utils": _hook_transformers_models,
            "vllm.transformers_utils.config": _hook_transformers_config,
            "vllm.config.model": _hook_model_config,
            "vllm.transformers_utils.model_arch_config_convertor": _hook_arch_convertor,
            "vllm.model_executor.models.transformers.base": _hook_base,
            "vllm.model_executor.models.transformers.moe": _hook_moe,
            "vllm.model_executor.models.transformers": _hook_transformers_models,
            "vllm.renderers.online_renderer": _hook_completion_renderer,
            "transformers.models.hy_v4_flash.modeling_hy_v4_flash": _hook_hy_modeling,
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
