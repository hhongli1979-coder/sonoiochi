# Copyright 2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

"""Register for unary functions."""
from functools import wraps
from mindspore.ops._register_for_op import ZeroPreservingUnaryFunctionRegistry


zero_preserving_unary_function_registry = ZeroPreservingUnaryFunctionRegistry()
PLATFORM_STUB = "    Supported Platforms"


def register_zero_preserving_unary_func(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        return fn(*args, **kwargs)
    zero_preserving_unary_function_registry.register(fn)
    return wrapped


def get_zero_preserving_unary_funcs():
    return [fn.__name__ for fn in zero_preserving_unary_function_registry.funcs]


def get_zero_preserving_unary_func_supported_platforms(func_name):
    """Get supported platforms for function"""
    fn = zero_preserving_unary_function_registry.func_map.get(func_name, None)
    if not fn:
        raise ValueError(f"{func_name} not registered for `ZeroPreservingUnaryFunctionRegistry`")
    op_doc = fn.__doc__.splitlines(True)
    for idx, line in enumerate(op_doc):
        if line[:len(PLATFORM_STUB)] == PLATFORM_STUB:
            return op_doc[idx + 1]
    return "\n"
