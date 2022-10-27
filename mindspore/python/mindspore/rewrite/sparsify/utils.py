# Copyright 2022 Huawei Technologies Co., Ltd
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
"""sparsify utils"""
import builtins
import inspect
import types
from enum import Enum, auto
from typing import NamedTuple, List, Any

from mindspore import ops, CSRTensor, COOTensor
from mindspore.rewrite.namespace import get_functional


class ArgType(Enum):
    DENSE = auto()
    CSR = auto()
    COO = auto()
    CONSTANT = auto()
    ANY = auto()


class SparseFunc(NamedTuple):
    name: str
    inputs: Tuple[Any, ...]
    output: Any


# map function to a list of strings or SparseFunc, each representing the name of a sparse function,
sparse_rules_list = {
    ops.reduce_sum: ["csr_reduce_sum"],
    ops.mul: ["csr_mul"]
}


builtin_ops = {i for i, v in vars(builtins).items() if isinstance(v, types.BuiltinFunctionType)}
arg_type_map = {Tensor: ArgType.DENSE, CSRTensor: ArgType.CSR, COOTensor: ArgType.COO}


def get_arg_type(annotation):
    arg_type = arg_type_map.get(annotation, None)
    if not arg_type:
        if annotation in (int, float, bool, str):
            return ArgType.CONSTANT
        raise ValueError(f"type {annotation} cannot be mapped to ArgType")
    return arg_type


def get_sparse_func(rule):
    if isinstance(rule, str):
        sparse_func = get_functional(rule)
        sig = inspect.signature(sparse_func)
        inputs = []
        for i in sig.parameters.values():
            if i.default != inspect.Parameter.empty:
                break
            input_type = arg_type_map.get(i.annotation, ArgType.CONSTANT)
            inputs.append(input_type)
        output_type = arg_type_map.get(sig.return_annotation, None)
        return SparseFunc(rule, tuple(inputs), output_type)
    if isinstance(rule, SparseFunc):
        return rule
    raise ValueError(f"sparse rule {rule} should be either a string or a SparseFunc")
