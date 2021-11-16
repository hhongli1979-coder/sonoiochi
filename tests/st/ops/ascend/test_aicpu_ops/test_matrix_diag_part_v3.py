# Copyright 2021 Huawei Technologies Co., Ltd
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
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.ops.composite import GradOperation
import pytest



class NetMatrixDiagPartV3(nn.Cell):
    def __init__(self):
        super(NetMatrixDiagPartV3, self).__init__()
        align = 'RIGHT_LEFT'
        self.matrixDiagPartV3 = P.MatrixDiagPartV3(align=align)

    def construct(self, x, k, padding_value):
        return self.matrixDiagPartV3(x, k, padding_value)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_diag_part_v3_int8():
    x = Tensor(np.array(Tensor(np.array([[[1, 2, 3, 4],
                                          [5, 6, 7, 8],
                                          [9, 8, 7, 6]],
                                         [[5, 4, 3, 2],
                                          [1, 2, 3, 4],
                                          [5, 6, 7, 8]]]))).astype(np.int8))
    k = Tensor(np.array([1, 3]).astype(np.int32))
    padding_value = Tensor(np.array([9]).astype(np.int8))
    expect = Tensor(np.array([[[9, 9, 4],
                               [9, 3, 8],
                               [2, 7, 6]],
                              [[9, 9, 2],
                               [9, 3, 4],
                               [4, 3, 8]]]).astype(np.int8))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k, padding_value)
    assert (output.asnumpy() == expect).all()
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k, padding_value)
    assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_diag_part_v3_uint8():
    x = Tensor(np.array(Tensor(np.array([[[1, 2, 3, 4],
                                          [5, 6, 7, 8],
                                          [9, 8, 7, 6]],
                                         [[5, 4, 3, 2],
                                          [1, 2, 3, 4],
                                          [5, 6, 7, 8]]]))).astype(np.uint8))
    k = Tensor(np.array([1, 3]).astype(np.int32))
    padding_value = Tensor(np.array([9]).astype(np.uint8))
    expect = Tensor(np.array([[[9, 9, 4],
                               [9, 3, 8],
                               [2, 7, 6]],
                              [[9, 9, 2],
                               [9, 3, 4],
                               [4, 3, 8]]]).astype(np.uint8))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k,  padding_value)
    assert (output.asnumpy() == expect).all()
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k,  padding_value)
    assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_diag_part_v3_int16():
    x = Tensor(np.array(Tensor(np.array([[[1, 2, 3, 4],
                                          [5, 6, 7, 8],
                                          [9, 8, 7, 6]],
                                         [[5, 4, 3, 2],
                                          [1, 2, 3, 4],
                                          [5, 6, 7, 8]]]))).astype(np.int16))
    k = Tensor(np.array([1, 3]).astype(np.int32))
    padding_value = Tensor(np.array([9]).astype(np.int16))
    expect = Tensor(np.array([[[9, 9, 4],
                               [9, 3, 8],
                               [2, 7, 6]],
                              [[9, 9, 2],
                               [9, 3, 4],
                               [4, 3, 8]]]).astype(np.int16))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k,padding_value)
    assert (output.asnumpy() == expect).all()
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k, padding_value)
    assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_diag_part_v3_uint16():
    x = Tensor(np.array(Tensor(np.array([[[1, 2, 3, 4],
                                          [5, 6, 7, 8],
                                          [9, 8, 7, 6]],
                                         [[5, 4, 3, 2],
                                          [1, 2, 3, 4],
                                          [5, 6, 7, 8]]]))).astype(np.uint16))
    k = Tensor(np.array([1, 3]).astype(np.int32))
    padding_value = Tensor(np.array([9]).astype(np.uint16))
    expect = Tensor(np.array([[[9, 9, 4],
                               [9, 3, 8],
                               [2, 7, 6]],
                              [[9, 9, 2],
                               [9, 3, 4],
                               [4, 3, 8]]]).astype(np.uint16))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k, padding_value)
    assert (output.asnumpy() == expect).all()
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k,padding_value)
    assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_diag_part_v3_int32():
    x = Tensor(np.array(Tensor(np.array([[[1, 2, 3, 4],
                                          [5, 6, 7, 8],
                                          [9, 8, 7, 6]],
                                         [[5, 4, 3, 2],
                                          [1, 2, 3, 4],
                                          [5, 6, 7, 8]]]))).astype(np.int32))
    k = Tensor(np.array([1, 3]).astype(np.int32))
    padding_value = Tensor(np.array([9]).astype(np.int32))
    expect = Tensor(np.array([[[9, 9, 4],
                               [9, 3, 8],
                               [2, 7, 6]],
                              [[9, 9, 2],
                               [9, 3, 4],
                               [4, 3, 8]]]).astype(np.int32))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k, padding_value)
    assert (output.asnumpy() == expect).all()
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k, padding_value)
    assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_diag_part_v3_uint32():
    x = Tensor(np.array(Tensor(np.array([[[1, 2, 3, 4],
                                          [5, 6, 7, 8],
                                          [9, 8, 7, 6]],
                                         [[5, 4, 3, 2],
                                          [1, 2, 3, 4],
                                          [5, 6, 7, 8]]]))).astype(np.uint32))
    k = Tensor(np.array([1, 3]).astype(np.int32))
    padding_value = Tensor(np.array([9]).astype(np.uint32))
    expect = Tensor(np.array([[[9, 9, 4],
                               [9, 3, 8],
                               [2, 7, 6]],
                              [[9, 9, 2],
                               [9, 3, 4],
                               [4, 3, 8]]]).astype(np.uint32))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k, padding_value)
    assert (output.asnumpy() == expect).all()
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k, padding_value)
    assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_diag_part_v3_int64():
    x = Tensor(np.array(Tensor(np.array([[[1, 2, 3, 4],
                                          [5, 6, 7, 8],
                                          [9, 8, 7, 6]],
                                         [[5, 4, 3, 2],
                                          [1, 2, 3, 4],
                                          [5, 6, 7, 8]]]))).astype(np.int64))
    k = Tensor(np.array([1, 3]).astype(np.int32))
    padding_value = Tensor(np.array([9]).astype(np.int64))
    expect = Tensor(np.array([[[9, 9, 4],
                               [9, 3, 8],
                               [2, 7, 6]],
                              [[9, 9, 2],
                               [9, 3, 4],
                               [4, 3, 8]]]).astype(np.int64))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k, padding_value)
    assert (output.asnumpy() == expect).all()
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k, padding_value)
    assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_diag_part_v3_uint64():
    x = Tensor(np.array(Tensor(np.array([[[1, 2, 3, 4],
                                          [5, 6, 7, 8],
                                          [9, 8, 7, 6]],
                                         [[5, 4, 3, 2],
                                          [1, 2, 3, 4],
                                          [5, 6, 7, 8]]]))).astype(np.uint64))
    k = Tensor(np.array([1, 3]).astype(np.int32))
    padding_value = Tensor(np.array([9]).astype(np.uint64))
    expect = Tensor(np.array([[[9, 9, 4],
                               [9, 3, 8],
                               [2, 7, 6]],
                              [[9, 9, 2],
                               [9, 3, 4],
                               [4, 3, 8]]]).astype(np.uint64))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k, padding_value)
    assert (output.asnumpy() == expect).all()
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k, padding_value)
    assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_diag_part_v3_float16():
    x = Tensor(np.array(Tensor(np.array([[[1, 2, 3, 4],
                                          [5, 6, 7, 8],
                                          [9, 8, 7, 6]],
                                         [[5, 4, 3, 2],
                                          [1, 2, 3, 4],
                                          [5, 6, 7, 8]]]))).astype(np.float16))
    k = Tensor(np.array([1, 3]).astype(np.int32))
    padding_value = Tensor(np.array([9]).astype(np.float16))
    expect = Tensor(np.array([[[9, 9, 4],
                               [9, 3, 8],
                               [2, 7, 6]],
                              [[9, 9, 2],
                               [9, 3, 4],
                               [4, 3, 8]]]).astype(np.float16))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k, padding_value)
    assert (output.asnumpy() == expect).all()
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k, padding_value)
    assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_diag_part_v3_float32():
    x = Tensor(np.array(Tensor(np.array([[[1, 2, 3, 4],
                                          [5, 6, 7, 8],
                                          [9, 8, 7, 6]],
                                         [[5, 4, 3, 2],
                                          [1, 2, 3, 4],
                                          [5, 6, 7, 8]]]))).astype(np.float32))
    k = Tensor(np.array([1, 3]).astype(np.int32))
    padding_value = Tensor(np.array([9]).astype(np.float32))
    expect = Tensor(np.array([[[9, 9, 4],
                               [9, 3, 8],
                               [2, 7, 6]],
                              [[9, 9, 2],
                               [9, 3, 4],
                               [4, 3, 8]]]).astype(np.float32))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k, padding_value)
    assert (output.asnumpy() == expect).all()
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k,  padding_value)
    assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_diag_part_v3_float64():
    x = Tensor(np.array(Tensor(np.array([[[1, 2, 3, 4],
                                          [5, 6, 7, 8],
                                          [9, 8, 7, 6]],
                                         [[5, 4, 3, 2],
                                          [1, 2, 3, 4],
                                          [5, 6, 7, 8]]]))).astype(np.float64))
    k = Tensor(np.array([1, 3]).astype(np.int32))
    padding_value = Tensor(np.array([9]).astype(np.float64))
    expect = Tensor(np.array([[[9, 9, 4],
                               [9, 3, 8],
                               [2, 7, 6]],
                              [[9, 9, 2],
                               [9, 3, 4],
                               [4, 3, 8]]]).astype(np.float64))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k, padding_value)
    assert (output.asnumpy() == expect).all()
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    matrixDiagV3 = NetMatrixDiagPartV3()
    output = matrixDiagV3(x, k,  padding_value)
    assert (output.asnumpy() == expect).all()



class MatrixGrad(nn.Cell):
    def __init__(self, network):
        super(MatrixGrad, self).__init__()
        self.grad = GradOperation(get_all=True, sens_param=True)
        self.network = network

    def construct(self, input_, output_grad):
        return self.grad(self.network)(input_, output_grad)

@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_grad():
    x = Tensor(np.array(Tensor(np.array([[[1, 2, 3, 4],
                                          [5, 6, 7, 8],
                                          [9, 8, 7, 6]],
                                         [[5, 4, 3, 2],
                                          [1, 2, 3, 4],
                                          [5, 6, 7, 8]]]))).astype(np.float32))
    k = Tensor(np.array([1, 3]).astype(np.int32))
    padding_value = Tensor(np.array([9]).astype(np.float32))
    grad = Tensor(np.array([[[9, 9, 4],
                               [9, 3, 8],
                               [2, 7, 6]],
                              [[9, 9, 2],
                               [9, 3, 4],
                               [4, 3, 8]]]).astype(np.float32))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    net = MatrixGrad(NetMatrixDiagPartV3())
    output = net(x, k, padding_value, grad)
    print(output.asnumpy())
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    net = MatrixGrad(NetMatrixDiagPartV3())
    output = net(x, k, padding_value, grad)
    print(output.asnumpy())



