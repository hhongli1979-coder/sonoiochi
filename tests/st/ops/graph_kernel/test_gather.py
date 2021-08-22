# Copyright 2020-2021 Huawei Technologies Co., Ltd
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
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P


class Net(nn.Cell):
    def __init__(self, axis):
        super(Net, self).__init__()
        self.gather = P.Gather()
        self.axis = axis

    def construct(self, x, ind):
        y = self.gather(x, ind, self.axis)
        return self.gather(y, ind, self.axis)


def get_output(x, ind, axis, enable_graph_kernel=False):
    context.set_context(enable_graph_kernel=enable_graph_kernel)
    net = Net(axis)
    output = net(x, ind)
    return output


def test_gather(shape_x, dtype, shape_ind, axis):
    x = Tensor(np.random.normal(0, 1, shape_x).astype(dtype))
    ind = Tensor(np.random.uniform(0, shape_x[axis], shape_ind).astype(np.int32))
    expect = get_output(x, ind, axis, False)
    output = get_output(x, ind, axis, True)

    expect_np = expect.asnumpy().copy()
    output_np = output.asnumpy().copy()

    assert np.allclose(expect_np, output_np, 0.0001, 0.0001)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_gpu():
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    test_gather((19717, 8, 1), np.float16, (108365,), 0)
