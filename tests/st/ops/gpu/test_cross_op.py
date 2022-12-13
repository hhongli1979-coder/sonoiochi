# Copyright 2022 Huawei Technologies Co., Ltd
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
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
import mindspore.common.dtype as mstype


class NetCross(nn.Cell):
    def __init__(self, dim):
        super(NetCross, self).__init__()
        self.dim = dim
        self.cross = P.Cross(self.dim)

    def construct(self, x1, x2):
        output = self.cross(x1, x2)
        return output


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_cross_graph():
    """
    Feature: Test the cross product function with graph
    Description: test cases for Cross
    Expectation: success
    """
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    cross = NetCross(dim=0)
    x1 = Tensor([[[0., 1., 2.],
                  [3., 4., 5.],
                  [6., 7., 8.]],

                 [[9., 10., 11.],
                  [12., 13., 14.],
                  [15., 16., 17.]],

                 [[18., 19., 20.],
                  [21., 22., 23.],
                  [24., 25., 26.]]], mstype.float16)

    x2 = Tensor([[[18., 19., 20.],
                  [21., 22., 23.],
                  [24., 25., 26.]],

                 [[9., 10., 11.],
                  [12., 13., 14.],
                  [15., 16., 17.]],

                 [[0., 1., 2.],
                  [3., 4., 5.],
                  [6., 7., 8.]]], mstype.float16)
    output = cross(x1, x2)
    expect_result = np.array([[[-162., -180., -198.],
                               [-216., -234., -252.],
                               [-270., -288., -306.]],

                              [[324., 360., 396.],
                               [432., 468., 504.],
                               [540., 576., 612.]],

                              [[-162., -180., -198.],
                               [-216., -234., -252.],
                               [-270., -288., -306.]]]).astype(np.float16)
    assert (output.asnumpy() == expect_result).all()


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_cross_pynative():
    """
    Feature: Test the cross product function with pynative
    Description: test cases for Cross
    Expectation: success
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
    cross = NetCross(dim=0)
    x1 = Tensor([[1, 2, 3], [4, 5, 6], [1, 2, 3]], mstype.float32)
    x2 = Tensor([[4, 5, 6], [1, 2, 3], [2, 3, 4]], mstype.float32)
    expect_result = np.array([[7, 11, 15],
                              [2, 4, 6],
                              [-15, -21, -27]]).astype(np.float32)
    output = cross(x1, x2)
    assert (output.asnumpy() == expect_result).all()
