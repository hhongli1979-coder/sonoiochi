# Copyright 2020 Huawei Technologies Co., Ltd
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
""" test_int64_support """
from mindspore.numpy.math_ops import square
import numpy as np
import mindspore.numpy as mnp
import mindspore.nn as nn
from mindspore import context
from mindspore.common.tensor import Tensor
from mindspore import ops
import mindspore as ms


def test_sponge_energy_support_complex64():
    """ test sponge support complex64"""
    class Net(nn.Cell):
        def __init__(self):
            super().__init__()
            self.fft3d = ops.FFT3D()
            self.abs_op = ops.Abs()
            self.square_op=ops.Square()

        def construct(self, inputs, BC): 
            energy = mnp.sum(self.square_op(self.abs_op(self.fft3d(inputs)).ravel()) * BC)
            return energy

    context.set_context(mode=context.GRAPH_MODE)
    input_np_x = np.random.randn(fftx=32, ffty=32, fftz=32).astype(np.complex)
    input_me_x = Tensor(input_np_x, ms.Complex64)
    input_np_BC = np.random.randn(32*32*(32//2+1)).astype(np.float)
    input_ms_BC = Tensor(input_np_BC, ms.float)
    net = Net()
    net(input_me_x, input_ms_BC).asnumpy()

def test_sponge_force_support_complex64():
    """ test sponge support complex64"""
    class Net(nn.Cell):
        def __init__(self):
            super().__init__()
            self.fft3d = ops.FFT3D()
            self.ifft3d = ops.FFT3D()
            self.abs_op = ops.Abs()
            self.square_op=ops.Square()

        def construct(self, inputs, pme_bc): 
            pme_FQ = self.fft3d(inputs) * pme_bc
            pme_Q = self.ifft3d(pme_FQ)
            return pme_Q

    context.set_context(mode=context.GRAPH_MODE)
    input_np_x = np.random.randn(fftx=32, ffty=32, fftz=32).astype(np.complex)
    input_me_x = Tensor(input_np_x, ms.Complex64)
    input_np_BC = np.random.randn(fftx=32, ffty=32, fftz=32//2+1).astype(np.float)
    input_ms_BC = Tensor(input_np_BC, ms.float)
    net = Net()
    net(input_me_x, input_ms_BC).asnumpy()