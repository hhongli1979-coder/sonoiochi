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
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P
import mindspore.common.dtype as ms
from mindspore.ops.composite import GradOperation


class ComplexAbs4TestMod(nn.Cell):
    def __init__(self):
        super(ComplexAbs4TestMod).__init__()
        self.complex_abs = P.ComplexAbs()

    def construct(self, input_complex):
        return self.complex_abs(input_complex)


class ComplexAbs4TestGrad(nn.Cell):
    def __init__(self, network_4_complex_abs):
        super(ComplexAbs4TestGrad, self).__init__()
        self.grad = GradOperation(get_all=True, sens_param=False)
        self.network_4_complex_abs = network_4_complex_abs

    def construct(self, input_data):
        grad_out = self.grad(self.network_4_complex_abs)(input_data)
        return grad_out


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_complex_abs_complex64_3x3():
    """
    Feature:  ComplexAbs 1 input and 1 output.
    Description: Compatible with Tensorflow's ComplexAbs.
    Expectation: The result matches numpy implementation.
    """
    m = 3
    input_c = np.arange(m)[:, None] + np.complex('j') * np.arange(m)
    input_c = Tensor(input_c, ms.complex64)
    expected_out = np.array([[0, 1, 2], [1, 2. ** 0.5, 5. ** 0.5], [2, 5. ** 0.5, 8. ** 0.5]], np.float32)
    complex_abs_net = ComplexAbs4TestMod()
    complex_abs_ms_out = complex_abs_net(input_c)

    np.testing.assert_almost_equal(complex_abs_ms_out, expected_out)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_complex_abs_grad_complex64_3x3():
    """
    Feature:  ComplexAbs 1 input and 1 output.
    Description: Compatible with Tensorflow's ComplexAbs.
    Expectation: The result matches numpy implementation.
    """
    n = 3
    input_g = np.arange(n)[:, None] + np.complex('j') * np.arange(n)
    input_g = Tensor(input_g, ms.complex64)
    grad_expect_real = np.array([[0, 0, 0], [1, 1. / (2. ** 0.5), 1. / (5. ** 0.5)],
                                 [1, 2. / (5. ** 0.5), 2. / (8. ** 0.5)]], np.float32)
    grad_expect_imag = np.array([[0, 1, 1], [0, 1. / (2. ** 0.5), 2. / (5. ** 0.5)],
                                 [0, 1. / (5. ** 0.5), 2. / (8. ** 0.5)]], np.float32)
    grad_net = ComplexAbs4TestGrad(ComplexAbs4TestMod())
    grad_output = grad_net(input_g)[0].asnumpy()
    grad_output_real = np.real(grad_output)
    grad_output_imag = np.imag(grad_output)
    np.testing.assert_almost_equal(grad_expect_real, grad_output_real)
    np.testing.assert_almost_equal(grad_expect_imag, grad_output_imag)
