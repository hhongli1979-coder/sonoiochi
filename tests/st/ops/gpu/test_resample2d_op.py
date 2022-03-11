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
from mindspore import Tensor
import mindspore.ops.operations._inner_ops as inner
import numpy as np
import pytest


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_reample2d():
    """
    Feature: test forward process of resample2D operation
    Description:
        input:
        x1 = Tensor(np.arange(0, 1*2*3*3).reshape(1,2,3,3).astype(data_type))
        x2 = Tensor(np.arange(0, 1*3*3*3).reshape(1,3,3,3).astype(data_type))
    Expectation:
        [[[[6, 8, 8],
        [8, 8, 8],
        [8, 8, 8]],
        [[15, 17, 17],
        [17, 17, 17],
        [17, 17, 17]]]]
    """
    def resample2d_case(data_type):
        context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
        x1 = Tensor(np.arange(0, 1*2*3*3).reshape(1, 2, 3, 3).astype(data_type))
        x2 = Tensor(np.arange(0, 1*3*3*3).reshape(1, 3, 3, 3).astype(data_type))
        kernel_size = 1
        bilinear = True
        op = inner.Resample2D(kernel_size, bilinear)
        output = op(x1, x2)
        expect = np.array([[[[6, 8, 8],
                             [8, 8, 8],
                             [8, 8, 8]],
                            [[15, 17, 17],
                             [17, 17, 17],
                             [17, 17, 17]]]]).astype(data_type)

        assert (output.asnumpy() == expect).all()

    resample2d_case(np.float32)
    resample2d_case(np.float16)
