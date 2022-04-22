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
import mindspore.ops as P
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops.operations import _grad_ops as G


class CorrelationGrad(nn.Cell):
    def __init__(self, pad_size=3, kernel_size=3, max_displacement=20, stride1=1, stride2=2):
        super(CorrelationGrad, self).__init__()
        self.correlation_grad = G.CorrelationGrad(
            pad_size,
            kernel_size,
            max_displacement,
            stride1,
            stride2)

    def construct(self, x1, x2, dy):
        dx1, dx2 = self.correlation_grad(x1, x2, dy)
        return dx1, dx2


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_correlation_grad():
    """
    Feature: test backward process of correlation operation
    Description:
        input:
        x1 = Tensor(np.arange(0, 1*2*3*4).reshape(1, 2, 3, 4).astype(data_type))
        x2 = Tensor(np.arange(0, 1*2*3*4).reshape(1, 2, 3, 4).astype(data_type))
        op = P.Ones()
        dout = op((1, 1, 3, 4), x1.dtype)
    Expectation:
        output1:
            [[[[ 0.0000,  0.5000,  1.0000,  1.5000],
            [ 2.0000,  2.5000,  3.0000,  3.5000],
            [ 4.0000,  4.5000,  5.0000,  5.5000]],
            [[ 6.0000,  6.5000,  7.0000,  7.5000],
            [ 8.0000,  8.5000,  9.0000,  9.5000],
            [10.0000, 10.5000, 11.0000, 11.5000]]]]
        output2:
            [[[[ 0.0000,  0.5000,  1.0000,  1.5000],
            [ 2.0000,  2.5000,  3.0000,  3.5000],
            [ 4.0000,  4.5000,  5.0000,  5.5000]],
            [[ 6.0000,  6.5000,  7.0000,  7.5000],
            [ 8.0000,  8.5000,  9.0000,  9.5000],
            [10.0000, 10.5000, 11.0000, 11.5000]]]]
    """
    def correlation_gard_case(data_type):
        context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
        x1 = Tensor(np.arange(0, 1 * 2 * 3 * 4).reshape(1, 2, 3, 4).astype(data_type))
        x2 = Tensor(np.arange(0, 1 * 2 * 3 * 4).reshape(1, 2, 3, 4).astype(data_type))
        op = P.Ones()
        dout = op((1, 1, 3, 4), x1.dtype)
        grad = CorrelationGrad(pad_size=1, kernel_size=1, max_displacement=1, stride1=1, stride2=2)
        output = grad(x1, x2, dout)
        expect1 = np.array([[[[0.0000, 0.5000, 1.0000, 1.5000],
                              [2.0000, 2.5000, 3.0000, 3.5000],
                              [4.0000, 4.5000, 5.0000, 5.5000]],
                             [[6.0000, 6.5000, 7.0000, 7.5000],
                              [8.0000, 8.5000, 9.0000, 9.5000],
                              [10.0000, 10.5000, 11.0000, 11.5000]]]]).astype(data_type)
        expect2 = np.array([[[[0.0000, 0.5000, 1.0000, 1.5000],
                              [2.0000, 2.5000, 3.0000, 3.5000],
                              [4.0000, 4.5000, 5.0000, 5.5000]],
                             [[6.0000, 6.5000, 7.0000, 7.5000],
                              [8.0000, 8.5000, 9.0000, 9.5000],
                              [10.0000, 10.5000, 11.0000, 11.5000]]]]).astype(data_type)
        assert (output[0].asnumpy() == expect1).all()
        assert (output[1].asnumpy() == expect2).all()

    correlation_gard_case(np.float32)
    correlation_gard_case(np.float16)
