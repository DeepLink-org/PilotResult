from functools import wraps


def use_kernel_forward_from_hub(*args, **kwargs):
    def decorator(cls):
        return cls
    return decorator


def conditional_kv_expansion(func):
    @wraps(func)
    def wrapper(self, kv_nope, k_rot, query_length=None, **kwargs):
        return func(self, kv_nope, k_rot)
    return wrapper
