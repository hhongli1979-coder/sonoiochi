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
from mindspore import nn, Tensor
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.mark_utils import arg_mark


def genetate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)


class Net(nn.Cell):

    def construct(self, x, y, z):
        x.masked_scatter_(y, z)
        return x


def masked_scatter__forward_func(x, y, z):
    return Net()(x * 1, y, z)


def set_mode(mode):
    if mode == "GRAPH_MODE":
        ms.context.set_context(mode=ms.GRAPH_MODE,
                               jit_config={"jit_level": "O0"})
    else:
        ms.context.set_context(mode=ms.PYNATIVE_MODE)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
def test_tensor_masked_scatter_(mode):
    """
    Feature: tensor.masked_scatter_
    Description: Verify the result of tensor.masked_scatter_
    Expectation: success
    """
    set_mode(mode)
    net = Net()
    x = Tensor(np.array([1., 2., 3., 4.]), ms.float32)
    mask = Tensor(np.array([True, True, False, True]), ms.bool_)
    source = Tensor(np.array([5., 6., 7.]), ms.float32)
    output = net(x, mask, source)
    expect_output = Tensor(np.asarray([5., 6., 3., 7.]), ms.float32)
    assert np.allclose(output.asnumpy(), expect_output.asnumpy())


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='unessential')
def test_tensor_masked_scatter__dynamic_shape():
    """
    Feature: dynamic shape forward, backward features.
    Description: Verify the result of tensor.masked_scatter_
    Expectation: success
    """
    x1 = ms.Tensor(genetate_random_input((3, 3), np.float32))
    mask1 = ms.Tensor(genetate_random_input((3, 3), np.bool_))
    source1 = ms.Tensor(genetate_random_input((3, 3), np.float32))

    x2 = ms.Tensor(genetate_random_input((3, 3, 3), np.float32))
    mask2 = ms.Tensor(genetate_random_input((3, 3, 3), np.bool_))
    source2 = ms.Tensor(genetate_random_input((3, 3, 3), np.float32))

    TEST_OP(masked_scatter__forward_func,
            [[x1, mask1, source1], [x2, mask2, source2]],
            "inplace_masked_scatter",
            disable_mode=['GRAPH_MODE'],
            inplace_update=True)
