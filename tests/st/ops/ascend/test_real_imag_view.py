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
from tests.mark_utils import arg_mark

import numpy as np
import mindspore.context as context
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
from mindspore.common import dtype as mstype
from mindspore.ops import auto_generate


class NetRealImagView(nn.Cell):
    def __init__(self, is_real=True):
        super(NetRealImagView, self).__init__()
        self.real_view = auto_generate.real_view
        self.imag_view = auto_generate.imag_view

    def construct(self, inputs):
        real = self.real_view(inputs)
        imag = self.imag_view(inputs)
        return real, imag


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_real_imag_view():
    """
    Feature: RealImagView ascend kernel
    Description: test the rightness of RealImagView ascend kernel
    Expectation: the output is same as np output
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    real_imag_view = NetRealImagView()
    real = Tensor([1.1, 2.2, 3.3, 4.4, 5.5, 6.6], mstype.float32)
    imag = Tensor([7.7, 8.8, 9.9, 10.0, 11.1, 12.2], mstype.float32)
    x = ops.Complex()(real, imag)
    output = real_imag_view(x)
    assert output[0].dtype == mstype.float32
    assert output[1].dtype == mstype.float32
    assert np.array_equal(output[0].asnumpy(), real.asnumpy())
    assert np.array_equal(output[1].asnumpy(), imag.asnumpy())

    real = Tensor([1.1, 2.2, 3.3, 4.4, 5.5, 6.6], mstype.float64)
    imag = Tensor([7.7, 8.8, 9.9, 10.0, 11.1, 12.2], mstype.float64)
    x = ops.Complex()(real, imag)
    output = real_imag_view(x)
    assert output[0].dtype == mstype.float64
    assert output[1].dtype == mstype.float64
    assert np.array_equal(output[0].asnumpy(), real.asnumpy())
    assert np.array_equal(output[1].asnumpy(), imag.asnumpy())
