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

import numpy as np
import pytest

import mindspore.context as context
import mindspore.nn as nn
import mindspore.ops as P
from mindspore import Tensor
from mindspore.ops.operations import _grad_ops as G


class Resample2dGrad(nn.Cell):
    def __init__(self, kernel_size=1, bilinear=True):
        super(Resample2dGrad, self).__init__()
        self.resample2d_grad = G.Resample2dGrad(kernel_size, bilinear)

    def construct(self, x1, x2, dy):
        dout1, dout2 = self.resample2d_grad(x1, x2, dy)
        return dout1, dout2


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_resample2d_grad():
    """
    Feature: test backward process of resample2D operation
    Description:
        input:
            x1 = Tensor(np.arange(0,1*2*3*3).reshape(1,2,3,3).astype(data_type))
            x2 = Tensor(np.arange(0,1*3*3*3).reshape(1,3,3,3).astype(data_type))
            op = P.Ones()
            dout = op((x2.shape[0],x1.shape[1],x2.shape[2],x2.shape[3]), x1.dtype)
    Expectation:
        output1:
            [[[[0, 0, 0],
            [0, 0, 0],
            [1, 0, 8]],
            [[0, 0, 0],
            [0, 0, 0],
            [1, 0, 8]]]]
        output2:
            [[[[2, 0, 0],
            [0, 0, 0],
            [0, 0, 0]],
            [[0, 0, 0],
            [0, 0, 0],
            [0, 0, 0]],
            [[2, 0, 0],
            [0, 0, 0],
            [0, 0, 0]]]]
    """
    def resample2d_gard_case(data_type):
        context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
        x1 = Tensor(np.arange(0, 1 * 2 * 3 * 3).reshape(1, 2, 3, 3).astype(data_type))
        x2 = Tensor(np.arange(0, 1 * 3 * 3 * 3).reshape(1, 3, 3, 3).astype(data_type))
        op = P.Ones()
        dout = op((x2.shape[0], x1.shape[1], x2.shape[2], x2.shape[3]), x1.dtype)
        kernel_size = 1
        bilinear = True
        grad = Resample2dGrad(kernel_size, bilinear)
        output = grad(x1, x2, dout)
        expect1 = np.array([[[[0, 0, 0],
                              [0, 0, 0],
                              [1, 0, 8]],
                             [[0, 0, 0],
                              [0, 0, 0],
                              [1, 0, 8]]]]).astype(data_type)
        expect2 = np.array([[[[2, 0, 0],
                              [0, 0, 0],
                              [0, 0, 0]],
                             [[0, 0, 0],
                              [0, 0, 0],
                              [0, 0, 0]],
                             [[2, 0, 0],
                              [0, 0, 0],
                              [0, 0, 0]]]]).astype(data_type)
        assert (output[0].asnumpy() == expect1).all()
        assert (output[1].asnumpy() == expect2).all()

    resample2d_gard_case(np.float32)
    resample2d_gard_case(np.float16)
