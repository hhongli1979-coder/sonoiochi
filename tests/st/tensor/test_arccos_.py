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
# pylint: disable=unused-variable
import numpy as np
import mindspore as ms
from mindspore import ops
from mindspore import Tensor
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.mark_utils import arg_mark


class Net(ms.nn.Cell):
    def construct(self, x):
        x = x * 2
        return Tensor.arccos_(x)


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)


def inplace_acos_forward_func(x):
    return Net()(x)


def inplace_acos_backward_func(x):
    grad = ops.GradOperation(get_all=True)
    return grad(Net())(x)


def np_acos(x):
    x = x * 2
    return np.arccos(x)


def np_acos_grad(x):
    x = x * 2
    return np.arccos(x) * -(1 / np.sqrt((-np.power(x, 2) + 1)))


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='unessential')
def test_inplace_acos_normal():
    """
    Feature: standard forward, backward features.
    Description: test function inplace acos.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 2, 3, 4), np.float32)
    expect_output = np_acos(x)
    expect_grad = np_acos_grad(x)

    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    output = inplace_acos_forward_func(ms.Tensor(x))
    grad = inplace_acos_backward_func(ms.Tensor(x))

    np.allclose(output.asnumpy(), expect_output, rtol=1e-5, equal_nan=True)
    np.allclose(grad[0].asnumpy(), expect_grad, rtol=1e-5, equal_nan=True)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_inplace_acos_dynamic():
    """
    Feature: dynamic shape forward, backward features.
    Description: test inplace acos forward with dynamic shape.
    Expectation: expect correct result.
    """
    tensor_x1 = ms.Tensor(generate_random_input((2, 3), np.float32))
    tensor_x2 = ms.Tensor(generate_random_input((3, 4, 5), np.float32))

    TEST_OP(inplace_acos_forward_func, [[tensor_x1], [tensor_x2]], 'inplace_acos',
            disable_mode=['GRAPH_MODE', 'GRAPH_MODE_O0'])
