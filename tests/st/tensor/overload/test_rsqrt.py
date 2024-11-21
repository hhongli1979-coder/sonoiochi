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
from tests.mark_utils import arg_mark
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.st.utils import test_utils

class Net(nn.Cell):
    def construct(self, x):
        return x.rsqrt()


@test_utils.run_with_cell
def rsqrt_forward_func(x):
    return x.rsqrt()

@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend',
                      'platform_ascend910b'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_rsqrt(mode):
    """
    Feature: Tensor.rsqrt
    Description: Verify the result of Tensor.rsqrt
    Expectation: success
    """
    ms.set_context(mode=mode, jit_config={"jit_level": "O0"})
    x = Tensor(np.array([1.0, 4.0]), ms.float32)
    net = Net()
    output_x = net(x)
    expect_x = Tensor(np.array([1.0, 0.5]), ms.float32)
    assert np.allclose(output_x.asnumpy(), expect_x.asnumpy())


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_tensor_rsqrt_dynamic():
    """
    Feature: Test neg op.
    Description: Test neg dynamic shape.
    Expectation: the result match with expected result.
    """
    x1 = ms.Tensor(np.random.randn(4, 5, 6).astype(np.float32))
    x2 = ms.Tensor(np.random.randn(3, 2, 5, 1).astype(np.float32))
    TEST_OP(rsqrt_forward_func, [[x1], [x2]], 'rsqrt', disable_mode=['GRAPH_MODE'])
