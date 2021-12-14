# Copyright 2021 Huawei Technologies Co., Ltd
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
"""st for scipy.utils"""

import pytest
import numpy as onp
from mindspore import context, Tensor, nn
from mindspore import ms_function
from mindspore import ops
from mindspore.common import dtype as mstype
from mindspore.scipy.utils import _safe_normalize, _to_tensor


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [context.GRAPH_MODE, context.PYNATIVE_MODE])
@pytest.mark.parametrize('shape', [(10,), (10, 1)])
@pytest.mark.parametrize('dtype', [onp.float32, onp.float64])
def test_safe_normalize(mode, shape, dtype):
    """
    Feature: ALL TO ALL
    Description: test cases for _safe_normalize
    Expectation: the result match scipy
    """
    context.set_context(mode=mode)
    x = onp.random.random(shape).astype(dtype)
    normalized_x, x_norm = _safe_normalize(Tensor(x))

    normalized_x = normalized_x.asnumpy()
    x_norm = x_norm.asnumpy()
    assert onp.allclose(onp.sum(normalized_x ** 2), 1)
    assert onp.allclose(x / x_norm, normalized_x)


def batched_inc(k):
    k += k * _to_tensor(1)
    return k


def singled_inc(k):
    k += _to_tensor(1)
    return k


class TestMsStr(nn.Cell):

    def __init__(self):
        super(TestMsStr, self).__init__()

    def construct(self, k=2, func_str="batched"):
        if func_str == "batched":
            return batched_inc(k)
        if func_str == "singled":
            return singled_inc(k)
        return _to_tensor(-1)


@ms_function
def test_ms_str(k=2, func_str="batched"):
    """
    Feature: ALL TO ALL
    Description: test cases for using py str in ms_function
    Expectation: the result matches to python
    """
    if func_str == "batched":
        return batched_inc(k)
    if func_str == "singled":
        return singled_inc(k)
    return _to_tensor(-1)


@ms_function
def grad_func(x, y, func_str="matmul"):
    if func_str == "matmul":
        return x * y
    return x + y


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [context.GRAPH_MODE, context.PYNATIVE_MODE])
@pytest.mark.parametrize('func_str', ["singled", "singled", "_test_"])
@pytest.mark.parametrize('k_iter', [1, 5])
def test_str(mode, func_str, k_iter):
    """
    Feature: ALL TO ALL
    Description: test cases for using py str in mindspore
    Expectation: the result matches to python
    """
    onp.random.seed(0)
    context.set_context(mode=mode)
    output1 = test_ms_str(k_iter, func_str)
    output2 = TestMsStr()(k_iter, func_str)
    benchmark = -1
    if func_str == "batched":
        benchmark = batched_inc(k_iter)
    elif func_str == "singled":
        benchmark = singled_inc(k_iter)
    assert output1.asnumpy() == benchmark
    assert output2.asnumpy() == benchmark

    # run grad with string input
    grad_op = ops.composite.GradOperation()
    x = Tensor([[0.5, 0.6, 0.4], [1.2, 1.3, 1.1]], dtype=mstype.float32)
    y = Tensor([[0.01, 0.3, 1.1], [0.1, 0.2, 1.3]], dtype=mstype.float32)
    grad_op(grad_func)(x, y, func_str)
