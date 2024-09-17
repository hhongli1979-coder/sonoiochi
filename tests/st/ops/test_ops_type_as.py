# Copyright 2023 Huawei Technocasties Co., Ltd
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
from tests.mark_utils import arg_mark
import pytest
import numpy as np
from mindspore.ops import type_as
import mindspore.common.dtype as mstype
import mindspore as ms
import tests.st.utils.test_utils as test_utils


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)

@test_utils.run_with_cell
def type_as_forward_func(x, y):
    return type_as(x, y)

@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_type_as_normal(context_mode):
    """
    Feature: pyboost function.
    Description: test function type_as forward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode,jit_config={"jit_level": "O0"})
    x = generate_random_input((1280, 1280), np.float16)
    y = generate_random_input((1280, 1280), np.float32)
    output = type_as_forward_func(ms.Tensor(x), ms.Tensor(y))
    assert output.asnumpy().dtype == 'float32'
    assert output.asnumpy().shape == (1280, 1280)


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_type_as_forward_dynamic_shape(context_mode):
    """
    Feature: pyboost function.
    Description: test function type_as forward with dynamic shape.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode,jit_config={"jit_level": "O0"})
    x1 = generate_random_input((2, 3, 4, 5), np.float32)
    y1 = generate_random_input((1, 2, 3, 4), np.float16)
    output = type_as_forward_func(ms.Tensor(x1), ms.Tensor(y1))
    assert output.asnumpy().dtype == 'float16'
    assert output.asnumpy().shape == (2, 3, 4, 5)
    x2 = generate_random_input((3, 4, 5, 6), np.float32)
    output = type_as_forward_func(ms.Tensor(x2), ms.Tensor(y1))
    assert output.asnumpy().dtype == 'float16'
    assert output.asnumpy().shape == (3, 4, 5, 6)


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_type_as_forward_dynamic_rank(context_mode):
    """
    Feature: pyboost function.
    Description: test function type_as forward with dynamic rank.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode,jit_config={"jit_level": "O0"})
    x1 = generate_random_input((1280, 1280, 3, 3), np.float64)
    y1 = generate_random_input((1, 1, 3, 3), np.float32)
    output = type_as_forward_func(ms.Tensor(x1), ms.Tensor(y1))
    assert output.asnumpy().dtype == 'float32'
    assert output.asnumpy().shape == (1280, 1280, 3, 3)
    x2 = generate_random_input((320, 320), np.float64)
    output = type_as_forward_func(ms.Tensor(x2), ms.Tensor(y1))
    assert output.asnumpy().dtype == 'float32'
    assert output.asnumpy().shape == (320, 320)