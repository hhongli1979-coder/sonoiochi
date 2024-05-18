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
import mindspore.context as context
from mindspore import nn
from mindspore import Tensor
from mindspore.ops import composite as C
import mindspore.ops as P

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")

class Net(nn.Cell):
    def __init__(self, tanspose_a=False, transpose_b=False):
        super(Net, self).__init__()
        self.stridedslice = P.StridedSlice()
        self.matmul = P.MatMul(tanspose_a, transpose_b)

    def construct(self, x, begin, end, strides, mat):
        out = self.stridedslice(x, begin, end, strides) # (64, 1280)
        out = self.matmul(out, mat)
        return out

@pytest.mark.level1
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_stridedslice_view():
    """
    Feature: StridedSlice view operation
    Description: test the StridedSlice kernel, with view operation.
    Expectation: the output is same with numpy
    """
    x = np.random.rand(256, 1280).astype(np.float32) / 10
    mat = np.random.rand(1280, 3840).astype(np.float32) / 10
    begin = (0, 0)
    end = (64, 1280)
    strides = (1, 1)

    slice_net = Net()

    out = slice_net(Tensor(x), begin, end, strides, Tensor(mat))
    out_np = np.matmul(x[:64, :], mat)
    assert np.allclose(out.asnumpy(), out_np, rtol=10e-4, atol=10e-4)

@pytest.mark.level1
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_stridedslice_view_transpose():
    """
    Feature: StridedSlice view operation
    Description: test the StridedSlice kernel, with view operation.
    Expectation: the output is same with numpy
    """
    x = np.random.rand(256, 1280).astype(np.float32) / 10
    mat = np.random.rand(3840, 1280).astype(np.float32) / 10
    begin = (0, 0)
    end = (64, 1280)
    strides = (1, 1)

    slice_net = Net(tanspose_a=False, transpose_b=True)

    out = slice_net(Tensor(x), begin, end, strides, Tensor(mat))
    out_np = np.matmul(x[:64, :], mat.T)
    assert np.allclose(out.asnumpy(), out_np, rtol=10e-4, atol=10e-4)
