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
from tests.mark_utils import arg_mark
import numpy as np
import pytest
import mindspore as ms


class Net(ms.nn.Cell):
    def construct(self, x, y, alpha):
        return ms.ops.auto_generate.add_ext(x, y, alpha)

class TensorNet(ms.nn.Cell):
    def construct(self, x, y, alpha):
        return x.add(y, alpha=alpha)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_scalar_tensor_to_scalar(mode):
    """
    Feature: default cast of scalar tensor
    Description: scalar input support scalar tensor input by default
    Expectation: success
    """
    ms.set_context(mode=mode, jit_level="O0")

    # test int scalar
    x = ms.Tensor(2)
    y = ms.Tensor(3)
    expected_output = 17
    net = Net()
    tensor_net = TensorNet()
    for dtype in [ms.int8, ms.int16, ms.int32, ms.int64, ms.uint8]:
        alpha = ms.Tensor(5, dtype=dtype)
        output = net(x, y, alpha)
        assert np.allclose(output.asnumpy(), expected_output, rtol=0, atol=0)
        output = tensor_net(x, y, alpha)
        assert np.allclose(output.asnumpy(), expected_output, rtol=0, atol=0)

    # test float scalar
    x = ms.Tensor(2.0)
    y = ms.Tensor(3.0)
    expected_output = 17.0
    net = Net()
    tensor_net = TensorNet()
    for dtype in [ms.float16, ms.float32, ms.float64]:
        alpha = ms.Tensor(5, dtype=dtype)
        output = net(x, y, alpha)
        assert np.allclose(output.asnumpy(), expected_output, rtol=0, atol=0)
        output = tensor_net(x, y, alpha)
        assert np.allclose(output.asnumpy(), expected_output, rtol=0, atol=0)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_non_zero_dim_tensor_to_scalar(mode):
    """
    Feature: default cast of scalar tensor
    Description: non-zero dim tensor to scalar is not supported
    Expectation: raise ValueError
    """
    ms.set_context(mode=mode, jit_level="O0")

    # test int scalar
    x = ms.Tensor(2)
    y = ms.Tensor(3)
    net = Net()
    tensor_net = TensorNet()
    for dtype in [ms.int8, ms.int16, ms.int32, ms.int64, ms.uint8]:
        alpha = ms.Tensor([5], dtype=dtype)
        with pytest.raises(ValueError):
            net(x, y, alpha)
        with pytest.raises(ValueError):
            tensor_net(x, y, alpha)

    # test float scalar
    x = ms.Tensor(2.0)
    y = ms.Tensor(3.0)
    net = Net()
    tensor_net = TensorNet()
    for dtype in [ms.float16, ms.float32, ms.float64]:
        alpha = ms.Tensor([5], dtype=dtype)
        with pytest.raises(ValueError):
            net(x, y, alpha)
        with pytest.raises(ValueError):
            tensor_net(x, y, alpha)
