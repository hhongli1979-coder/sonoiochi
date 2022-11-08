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
"""Script for auto api generation of sparse zero-preserving unary ops"""
import os
import stat
import pathlib

from mindspore import ops, Tensor
from mindspore import dtype as mstype
from mindspore.ops.unary_function_register import get_zero_preserving_unary_funcs, \
    get_zero_preserving_unary_func_supported_platforms


DIR_PATH = pathlib.Path(__file__).parent.resolve()
API_EN_PATH = "../../../../../docs/api/api_python_en/mindspore.ops.function.rst"
FUNCTION_PATH = "../function/"
TEST_PATH = "../../../../../tests/st/sparse/test_sparse_unary_ops.py"
VALUE_ARG = Tensor([-1, 2], dtype=mstype.float32)
func_list = get_zero_preserving_unary_funcs()


def get_sparse_func(func, sparse_type, supported_platforms):
    """Returns sparse function api."""
    if sparse_type == "csr":
        tensor_type = "CSRTensor"
        tensor_stub = f"{tensor_type}(x.indptr, "
        sparse_args = ("        >>> indptr = Tensor([0, 1, 2, 2], dtype=mstype.int32)\n"
                       "        >>> indices = Tensor([3, 0], dtype=mstype.int32)\n"
                       "        >>> values = Tensor([-1, 2], dtype=mstype.float32)\n"
                       "        >>> shape = (3, 4)\n"
                       "        >>> x = CSRTensor(indptr, indices, values, shape)\n")
    elif sparse_type == "coo":
        tensor_type = "COOTensor"
        tensor_stub = f"{tensor_type}("
        sparse_args = ("        >>> indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)\n"
                       "        >>> values = Tensor([-1, 2], dtype=mstype.float32)\n"
                       "        >>> shape = (3, 4)\n"
                       "        >>> x = COOTensor(indices, values, shape)\n")
    else:
        raise ValueError(f"sparse type {sparse_type} not supported")
    return (f"\n\ndef {sparse_type}_{func}(x: {tensor_type}) -> {tensor_type}:\n"
            f"    '''\n    Returns {func} for {tensor_type}.\n\n"
            f"    Args:\n        x ({tensor_type}): A {sparse_type} tensor.\n\n    Returns:\n        {tensor_type}.\n\n"
            f"    Raises:\n        TypeError: If `x` is not a {tensor_type}.\n\n"
            f"    Supported Platforms:\n        ``Ascend`` ``GPU`` ``CPU``\n\n"
            f"    Examples:\n        >>> from mindspore import ops, Tensor\n{sparse_args}"
            f"        >>> output = ops.{sparse_type}_{func}(x)\n        >>> print(output.values)\n"
            f"        {str(getattr(ops, func)(Tensor([-1, 2], dtype=mstype.float32)))}\n    '''\n"
            f"    if not isinstance(x, {tensor_type}):\n"
            f"        raise_type_error('Expects {tensor_type} for {sparse_type}_{func}')\n"
            f"    return {tensor_stub}x.indices, {func}(x.values), x.shape)\n")


def get_code():
    """Generates the code for sparse function api."""
    buffer = ["from mindspore.common import CSRTensor, COOTensor\n"
              "from mindspore.ops.composite.multitype_ops._constexpr_utils import raise_type_error\n"
              "from mindspore.ops.function import *\n"]
    for func in func_list:
        supported_platforms = get_zero_preserving_unary_func_supported_platforms(func)
        csr_func = get_sparse_func(func, "csr", supported_platforms)
        coo_func = get_sparse_func(func, "coo", supported_platforms)
        buffer.append(csr_func)
        buffer.append(coo_func)
    buffer.append(f"""\n\n__all__ = [{', '.join([f'''"csr_{func}"''' for func in func_list] +
                                      [f'''"coo_{func}"''' for func in func_list])}]\n__all__.sort()\n""")
    with os.fdopen(os.open(os.path.join(DIR_PATH, FUNCTION_PATH + "sparse_unary_func.py"),
                           os.O_WRONLY | os.O_CREAT, stat.S_IRWXU), "w") as f:
        f.writelines(buffer)
    with os.fdopen(os.open(os.path.join(DIR_PATH, FUNCTION_PATH + "__init__.py"),
                           os.O_WRONLY | os.O_APPEND, stat.S_IRWXU), "a") as f:
        f.write("\nfrom .sparse_unary_func import *\n\n"
                "__all__.extend(sparse_unary_func.__all__)\n__all__.sort()\n")


def get_api():
    """Generates the documentation for sparse function api."""
    with open(os.path.join(DIR_PATH, API_EN_PATH), "r") as f:
        api_en = f.readlines()
    insert_idx = len(api_en)
    header_stub = "Sparse Functions"
    api_stub = "    mindspore.ops."
    for idx, line in enumerate(api_en):
        if line[:len(header_stub)] == header_stub:
            insert_idx = idx
    while insert_idx < len(api_en) and api_en[insert_idx][:len(api_stub)] != api_stub:
        insert_idx += 1
    for idx, func in enumerate(func_list):
        api_en.insert(insert_idx + 2 * idx, f"    mindspore.ops.csr_{func}\n")
        api_en.insert(insert_idx + 2 * idx + 1, f"    mindspore.ops.coo_{func}\n")
    with os.fdopen(os.open(os.path.join(DIR_PATH, API_EN_PATH),
                           os.O_WRONLY | os.O_TRUNC, stat.S_IRWXU), "w") as f:
        f.writelines(api_en)


def get_sparse_func_test(func, sparse_type, supported_platforms):
    """Returns sparse function test."""
    if sparse_type == "csr":
        sparse_args = ("    indptr = Tensor([0, 1, 4, 6], dtype=mstype.int32)\n"
                       "    indices = Tensor([3, 0, 1, 2, 1, 3], dtype=mstype.int32)\n"
                       "    values = Tensor(np.arange(6) - 3.5, dtype=mstype.float32)\n"
                       "    shape = (3, 4)\n"
                       "    x = CSRTensor(indptr, indices, values, shape)\n")
    elif sparse_type == "coo":
        sparse_args = ("    indices = Tensor([[0, 1], [1, 2]], dtype=mstype.int64)\n"
                       "    values = Tensor([-1, 2], dtype=mstype.float32)\n"
                       "    shape = (3, 4)\n"
                       "    x = COOTensor(indices, values, shape)\n")
    else:
        raise ValueError(f"sparse type {sparse_type} not supported")
    buffer = ["\n\n@pytest.mark.level0\n"]
    if "Ascend" in supported_platforms:
        buffer.append("@pytest.mark.platform_arm_ascend_training\n@pytest.mark.platform_x86_ascend_training\n")
    if "GPU" in supported_platforms:
        buffer.append("@pytest.mark.platform_x86_gpu_training\n")
    if "CPU" in supported_platforms:
        buffer.append("@pytest.mark.platform_x86_cpu\n")
    buffer.append(f"@pytest.mark.env_onecard\ndef test_{sparse_type}_{func}():\n"
                  f"    if get_platform() != 'linux':\n        return\n{sparse_args}\n"
                  f"    output = ops.{sparse_type}_{func}(x).values.asnumpy()\n"
                  f"    expect = np.{func}(x.values.asnumpy())\n    assert np.allclose(output, expect)\n")
    return buffer


def get_test():
    """Generates the code for sparse function test."""
    buffer = ["import pytest\nimport numpy as np\n"
              "from mindspore import CSRTensor, COOTensor, ops\n"]
    for func in func_list:
        supported_platforms = get_zero_preserving_unary_func_supported_platforms(func)
        buffer += get_sparse_func_test(func, "csr", supported_platforms)
        buffer += get_sparse_func_test(func, "coo", supported_platforms)
    with os.fdopen(os.open(os.path.join(DIR_PATH, TEST_PATH),
                           os.O_WRONLY | os.O_CREAT, stat.S_IRWXU), "w") as f:
        f.writelines(buffer)


if __name__ == "__main__":
    get_code()
    get_api()
    get_test()
