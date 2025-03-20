# Copyright 2025 Huawei Technologies Co., Ltd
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

import pytest
import numpy as np
import mindspore as ms
from mindspore import ops
from tests.mark_utils import arg_mark

@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
def test_meta_dsl_dense():
    """
    Feature: Meta DSL
    Description: Test Dense with Meta DSL.
    Expectation: No exception.
    """
    @ms.jit
    def dense_func(x, weight, bias):
        return ops.Dense()(x, weight, bias)

    # ms.set_context(save_graphs=True, save_graphs_path="./ir_dense")
    x = ms.Tensor([[-1., 1., 2.], [-3., -3., 1.]], ms.float32)
    weight = ms.Tensor([[-2., -2., -2.], [0., -1., 0.]], ms.float32)
    bias = ms.Tensor([0., 1.], ms.float32)
    out = dense_func(x, weight, bias)
    assert np.allclose(out.asnumpy(), np.array([[-4, 0], [10, 4]]))


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
def test_meta_dsl_dense_without_bias():
    """
    Feature: Meta DSL
    Description: Test Dense with Meta DSL.
    Expectation: No exception.
    """
    @ms.jit
    def dense_func(x, weight):
        return ops.Dense()(x, weight)

    x = ms.Tensor([[-1., 1., 2.], [-3., -3., 1.]], ms.float32)
    weight = ms.Tensor([[-2., -2., -2.], [0., -1., 0.]], ms.float32)
    out = dense_func(x, weight)
    assert np.allclose(out.asnumpy(), np.array([[-4, -1], [10, 3]]))


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
def test_meta_dsl_dense_bias_invalid():
    """
    Feature: Meta DSL
    Description: Test Dense with Meta DSL.
    Expectation: No exception.
    """
    @ms.jit
    def dense_func(x, weight, bias):
        return ops.Dense()(x, weight, bias)

    x = ms.Tensor(np.random.randn(4,), ms.float32)
    weight = ms.Tensor(np.random.randn(9, 4), ms.float32)
    bias = ms.Tensor(np.random.randn(9, 1), ms.float32)
    with pytest.raises(ValueError) as raise_info:
        dense_func(x, weight, bias)
    assert "if the dim of w is 2" in str(raise_info.value)


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
def test_meta_dsl_dense_grad():
    """
    Feature: Meta DSL
    Description: Test Dense with Meta DSL.
    Expectation: No exception.
    """
    @ms.jit
    def dense_func(x, weight, bias):
        return ops.Dense()(x, weight, bias)

    @ms.jit
    def grad_func(x, weight, bias):
        return ops.grad(dense_func)(x, weight, bias)

    x = ms.Tensor([[-1., 1., 2.], [-3., -3., 1.]], ms.float32)
    weight = ms.Tensor([[-2., -2., -2.], [0., -1., 0.]], ms.float32)
    bias = ms.Tensor([0., 1.], ms.float32)
    out = grad_func(x, weight, bias)
    assert np.allclose(out.asnumpy(), np.array([[0, 0, 0], [0, 0, 0]]))
