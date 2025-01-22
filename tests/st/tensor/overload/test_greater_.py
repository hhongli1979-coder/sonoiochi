# Copyright 2024 Huawei Technologies Co., Ltd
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
import numpy as np
import pytest
import tests.st.utils.test_utils as test_utils
from tests.mark_utils import arg_mark
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor


class Net(nn.Cell):
    def construct(self, x, y):
        x.greater_(y)
        return x

@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_greater_tensor_tensor(mode):
    """
    Feature: tensor.greater
    Description: Verify the result of tensor when dims argument is tuple.
    Expectation: success
    """
    ms.set_context(mode=mode, jit_config={"jit_level": "O0"})
    net = Net()
    x = Tensor(np.array([1, 2, 3]), ms.int32)
    y = Tensor(np.array([1, 1, 4]), ms.int32)
    out = net(x, y)
    expect_output = Tensor([False, True, False])
    assert np.allclose(out.asnumpy(), expect_output.asnumpy())


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_greater_tensor_scalar(mode):
    """
    Feature: tensor.greater
    Description: Verify the result of tensor when dims argument is tuple.
    Expectation: success
    """
    ms.set_context(mode=mode, jit_config={"jit_level": "O0"})
    net = Net()
    x = Tensor(np.array([1, 2, 3]), ms.int32)
    y = 2
    out = net(x, y)
    expect_output = Tensor([False, False, True])
    assert np.allclose(out.asnumpy(), expect_output.asnumpy())


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype), np.random.randn(*shape).astype(dtype)


@test_utils.run_with_cell
def greater_forward_func(x, other):
    x.greater_(other)
    return x


@arg_mark(plat_marks=['platform_ascend', 'platform_ascend910b'],
          level_mark='level0', card_mark='onecard', essential_mark='unessential')
def test_ops_equal_forward_dynamic_shape():
    """
    Feature: pyboost function.
    Description: test function gt forward with dynamic shape.
    Expectation: expect correct result.
    """
    x, y = generate_random_input((3, 4, 5, 6), np.float16)
    x = ms.Tensor(x, dtype=ms.float16)
    y = ms.Tensor(y, dtype=ms.float16)
    x2, y2 = generate_random_input((3, 4), np.float16)
    x2 = ms.Tensor(x2, dtype=ms.float16)
    y2 = ms.Tensor(y2, dtype=ms.float16)
    TEST_OP(greater_forward_func, [[x, y], [x2, y2]], '',
            disable_yaml_check=True, disable_mode=['GRAPH_MODE'], inplace_update=True)
    y3 = 1
    y4 = 2
    TEST_OP(greater_forward_func, [[x, y3], [x2, y4]], '',
            disable_yaml_check=True, disable_mode=['GRAPH_MODE'], inplace_update=True)
