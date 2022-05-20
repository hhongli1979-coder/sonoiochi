# Copyright 2021~2022 Huawei Technologies Co., Ltd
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
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P

context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

class Net(nn.Cell):
    def __init__(self,x):
        super(Net, self).__init__()
        self.matrix_logarithm = P.MatrixLogarithm()
        self.x = x
    def construct(self):
        return self.matrix_logarithm(self.x)


def test_net_complex64():
    """
    Feature:the dtyepe of input
    Description:the dtype of input is complex64 and the shape of input = [2, 2]
                input = [[1+2j, 2+1j], [4+1j, 5+2j]]
    Exception:result == [[0.6915578+1.7161837j, 0.6466522-0.3492821j],
                              [1.0242608-0.88736844j, 1.4467759+0.6400112j]]
    """
    x = np.array([[1+2j, 2+1j], [4+1j, 5+2j]]).astype(np.complex64)
    output_expect = np.array([[0.6915578+1.7161837j, 0.6466522-0.3492821j],
                              [1.0242608-0.88736844j, 1.4467759+0.6400112j]]).astype(np.complex64) 
    net = Net(Tensor(x))
    output = net()
    print((output.asnumpy()).shape)
    print(output_expect.shape)
    print(output.dtype)
    print(output_expect.dtype)
    assert np.allclose(output.asnumpy(), output_expect)


def test_net_complex128():
    """
    Feature:the dtyepe of input
    Description:the dtype of input is complex128 and the shape of input = [2, 2]
                input = [[1+2j, 2+1j], [4+1j, 5+2j]]
    Exception:result == [[0.69155775+1.71618359j, 0.64665196-0.34928196j],
                              [1.02426074-0.88736831j, 1.44677531+0.6400109j]]
    """
    x = np.array([[1+2j, 2+1j], [4+1j, 5+2j]]).astype(np.complex128)
    output_expect = np.array([[0.69155775+1.71618359j, 0.64665196-0.34928196j],
                              [1.02426074-0.88736831j, 1.44677531+0.6400109j]]).astype(np.complex128)
    net = Net(Tensor(x))
    output = net()
    print(output.dtype)
    print(output_expect.dtype)
    print((output.asnumpy()).shape)
    print(output_expect.shape)
    assert np.allclose(output.asnumpy(), output_expect)