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

import mindspore.context as context
from mindspore import Tensor, nn
import mindspore.ops.operations._inner_ops as inner
import numpy as np
import pytest


class Correlation(nn.Cell):
    def __init__(self, pad_size=3, kernel_size=3, max_displacement=20, stride1=1, stride2=2):
        super(Correlation, self).__init__()
        self.corr = inner.Correlation(pad_size, kernel_size, max_displacement, stride1, stride2)

    def construct(self, x1, x2):
        return self.corr(x1, x2)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_correlation():
    """
    Feature: test forward process of correlation operation
    Description:
        input:
        x1 = Tensor(np.arange(0, 1*2*3*4).reshape(1, 2, 3, 4).astype(data_type))
        x2 = Tensor(np.arange(0, 1*2*3*4).reshape(1, 2, 3, 4).astype(data_type))
    Expectation:
        [[[[72.,  85., 100., 117.],
        [136., 157., 180., 205.],
        [232., 261., 292., 325.]]]]
    """
    def correlation_case(data_type):
        context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
        x1 = Tensor(np.arange(0, 1 * 2 * 3 * 4).reshape(1, 2, 3, 4).astype(data_type))
        x2 = Tensor(np.arange(0, 1 * 2 * 3 * 4).reshape(1, 2, 3, 4).astype(data_type))
        corr_op = Correlation(pad_size=1, kernel_size=1, max_displacement=1, stride1=1, stride2=2)
        output = corr_op(x1, x2)
        expect = np.array([[[[72., 85., 100., 117.],
                             [136., 157., 180., 205.],
                             [232., 261., 292., 325.]]]]).astype(data_type)
        assert (output.asnumpy() == expect).all()

    correlation_case(np.float32)
    correlation_case(np.float16)
