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

context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")

class NetMatrixSetDiagV3(nn.Cell):
    def __init__(self, align = 'RIGHT_LEFT'):
        super(NetMatrixSetDiagV3, self).__init__()
        self.matrixSetDiagV3 = P.MatrixSetDiagV3(align=align)

    def construct(self, x, diagonal, k):
        return self.matrixSetDiagV3(x, diagonal, k)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_set_diag_v3_int8():
    x = Tensor(np.array([[[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]],
                         [[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]]]).astype(np.int8))
    diagonal = Tensor(np.array([[[0, 9, 1],
                                 [6, 5, 8],
                                 [1, 2, 3],
                                 [4, 5, 0]],
                                [[0, 1, 2],
                                 [5, 6, 4],
                                 [6, 1, 2],
                                 [3, 4, 0]]]).astype(np.int8))
    k = Tensor(np.array([-1, 2]).astype(np.int32))
    expect = np.array([[[1, 6, 9, 7],
                        [4, 2, 5, 1],
                        [7, 5, 3, 8]],
                       [[6, 5, 1, 7],
                        [3, 1, 6, 2],
                        [7, 4, 2, 4]]]).astype(np.int8)
    matrixSetDiagV3 = NetMatrixSetDiagV3()
    output = matrixSetDiagV3(x, diagonal, k)
    assert (output.asnumpy() == expect).all()

@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_set_diag_v3_uint8():
    x = Tensor(np.array([[[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]],
                         [[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]]]).astype(np.uint8))
    diagonal = Tensor(np.array([[[0, 9, 1],
                                 [6, 5, 8],
                                 [1, 2, 3],
                                 [4, 5, 0]],
                                [[0, 1, 2],
                                 [5, 6, 4],
                                 [6, 1, 2],
                                 [3, 4, 0]]]).astype(np.uint8))
    k = Tensor(np.array([-1, 2]).astype(np.int32))
    expect = np.array([[[1, 6, 9, 7],
                        [4, 2, 5, 1],
                        [7, 5, 3, 8]],
                       [[6, 5, 1, 7],
                        [3, 1, 6, 2],
                        [7, 4, 2, 4]]]).astype(np.uint8)
    matrixSetDiagV3 = NetMatrixSetDiagV3()
    output = matrixSetDiagV3(x, diagonal, k)
    assert (output.asnumpy() == expect).all()

@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_set_diag_v3_int16():
    x = Tensor(np.array([[[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]],
                         [[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]]]).astype(np.int16))
    diagonal = Tensor(np.array([[[0, 9, 1],
                                 [6, 5, 8],
                                 [1, 2, 3],
                                 [4, 5, 0]],
                                [[0, 1, 2],
                                 [5, 6, 4],
                                 [6, 1, 2],
                                 [3, 4, 0]]]).astype(np.int16))
    k = Tensor(np.array([-1, 2]).astype(np.int32))
    expect = np.array([[[1, 6, 9, 7],
                        [4, 2, 5, 1],
                        [7, 5, 3, 8]],
                       [[6, 5, 1, 7],
                        [3, 1, 6, 2],
                        [7, 4, 2, 4]]]).astype(np.int16)
    matrixSetDiagV3 = NetMatrixSetDiagV3()
    output = matrixSetDiagV3(x, diagonal, k)
    assert (output.asnumpy() == expect).all()

@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_set_diag_v3_uint16():
    x = Tensor(np.array([[[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]],
                         [[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]]]).astype(np.uint16))
    diagonal = Tensor(np.array([[[0, 9, 1],
                                 [6, 5, 8],
                                 [1, 2, 3],
                                 [4, 5, 0]],
                                [[0, 1, 2],
                                 [5, 6, 4],
                                 [6, 1, 2],
                                 [3, 4, 0]]]).astype(np.uint16))
    k = Tensor(np.array([-1, 2]).astype(np.int32))
    expect = np.array([[[1, 6, 9, 7],
                        [4, 2, 5, 1],
                        [7, 5, 3, 8]],
                       [[6, 5, 1, 7],
                        [3, 1, 6, 2],
                        [7, 4, 2, 4]]]).astype(np.uint16)
    matrixSetDiagV3 = NetMatrixSetDiagV3()
    output = matrixSetDiagV3(x, diagonal, k)
    assert (output.asnumpy() == expect).all()

@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_set_diag_v3_int32():
    x = Tensor(np.array([[[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]],
                         [[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]]]).astype(np.int32))
    diagonal = Tensor(np.array([[[0, 9, 1],
                                 [6, 5, 8],
                                 [1, 2, 3],
                                 [4, 5, 0]],
                                [[0, 1, 2],
                                 [5, 6, 4],
                                 [6, 1, 2],
                                 [3, 4, 0]]]).astype(np.int32))
    k = Tensor(np.array([-1, 2]).astype(np.int32))
    expect = np.array([[[1, 6, 9, 7],
                        [4, 2, 5, 1],
                        [7, 5, 3, 8]],
                       [[6, 5, 1, 7],
                        [3, 1, 6, 2],
                        [7, 4, 2, 4]]]).astype(np.int32)
    matrixSetDiagV3 = NetMatrixSetDiagV3()
    output = matrixSetDiagV3(x, diagonal, k)
    assert (output.asnumpy() == expect).all()

@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_set_diag_v3_uint32():
    x = Tensor(np.array([[[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]],
                         [[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]]]).astype(np.uint32))
    diagonal = Tensor(np.array([[[0, 9, 1],
                                 [6, 5, 8],
                                 [1, 2, 3],
                                 [4, 5, 0]],
                                [[0, 1, 2],
                                 [5, 6, 4],
                                 [6, 1, 2],
                                 [3, 4, 0]]]).astype(np.uint32))
    k = Tensor(np.array([-1, 2]).astype(np.int32))
    expect = np.array([[[1, 6, 9, 7],
                        [4, 2, 5, 1],
                        [7, 5, 3, 8]],
                       [[6, 5, 1, 7],
                        [3, 1, 6, 2],
                        [7, 4, 2, 4]]]).astype(np.uint32)
    matrixSetDiagV3 = NetMatrixSetDiagV3()
    output = matrixSetDiagV3(x, diagonal, k)
    assert (output.asnumpy() == expect).all()

@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_set_diag_v3_int64():
    x = Tensor(np.array([[[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]],
                         [[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]]]).astype(np.int64))
    diagonal = Tensor(np.array([[[0, 9, 1],
                                 [6, 5, 8],
                                 [1, 2, 3],
                                 [4, 5, 0]],
                                [[0, 1, 2],
                                 [5, 6, 4],
                                 [6, 1, 2],
                                 [3, 4, 0]]]).astype(np.int64))
    k = Tensor(np.array([-1, 2]).astype(np.int32))
    expect = np.array([[[1, 6, 9, 7],
                        [4, 2, 5, 1],
                        [7, 5, 3, 8]],
                       [[6, 5, 1, 7],
                        [3, 1, 6, 2],
                        [7, 4, 2, 4]]]).astype(np.int64)
    matrixSetDiagV3 = NetMatrixSetDiagV3()
    output = matrixSetDiagV3(x, diagonal, k)
    assert (output.asnumpy() == expect).all()

@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_set_diag_v3_uint64():
    x = Tensor(np.array([[[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]],
                         [[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]]]).astype(np.uint64))
    diagonal = Tensor(np.array([[[0, 9, 1],
                                 [6, 5, 8],
                                 [1, 2, 3],
                                 [4, 5, 0]],
                                [[0, 1, 2],
                                 [5, 6, 4],
                                 [6, 1, 2],
                                 [3, 4, 0]]]).astype(np.uint64))
    k = Tensor(np.array([-1, 2]).astype(np.int32))
    expect = np.array([[[1, 6, 9, 7],
                        [4, 2, 5, 1],
                        [7, 5, 3, 8]],
                       [[6, 5, 1, 7],
                        [3, 1, 6, 2],
                        [7, 4, 2, 4]]]).astype(np.uint64)
    matrixSetDiagV3 = NetMatrixSetDiagV3()
    output = matrixSetDiagV3(x, diagonal, k)
    assert (output.asnumpy() == expect).all()

@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_set_diag_v3_float16():
    x = Tensor(np.array([[[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]],
                         [[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]]]).astype(np.float16))
    diagonal = Tensor(np.array([[[0, 9, 1],
                                 [6, 5, 8],
                                 [1, 2, 3],
                                 [4, 5, 0]],
                                [[0, 1, 2],
                                 [5, 6, 4],
                                 [6, 1, 2],
                                 [3, 4, 0]]]).astype(np.float16))
    k = Tensor(np.array([-1, 2]).astype(np.int32))
    expect = np.array([[[1, 6, 9, 7],
                        [4, 2, 5, 1],
                        [7, 5, 3, 8]],
                       [[6, 5, 1, 7],
                        [3, 1, 6, 2],
                        [7, 4, 2, 4]]]).astype(np.float16)
    matrixSetDiagV3 = NetMatrixSetDiagV3()
    output = matrixSetDiagV3(x, diagonal, k)
    assert (output.asnumpy() == expect).all()

@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_set_diag_v3_float32():
    x = Tensor(np.array([[[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]],
                         [[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]]]).astype(np.float32))
    diagonal = Tensor(np.array([[[0, 9, 1],
                                 [6, 5, 8],
                                 [1, 2, 3],
                                 [4, 5, 0]],
                                [[0, 1, 2],
                                 [5, 6, 4],
                                 [6, 1, 2],
                                 [3, 4, 0]]]).astype(np.float32))
    k = Tensor(np.array([-1, 2]).astype(np.int32))
    expect = np.array([[[1, 6, 9, 7],
                        [4, 2, 5, 1],
                        [7, 5, 3, 8]],
                       [[6, 5, 1, 7],
                        [3, 1, 6, 2],
                        [7, 4, 2, 4]]]).astype(np.float32)
    matrixSetDiagV3 = NetMatrixSetDiagV3()
    output = matrixSetDiagV3(x, diagonal, k)
    assert (output.asnumpy() == expect).all()

@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matrix_set_diag_v3_float64():
    x = Tensor(np.array([[[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]],
                         [[7, 7, 7, 7],
                          [7, 7, 7, 7],
                          [7, 7, 7, 7]]]).astype(np.float64))
    diagonal = Tensor(np.array([[[0, 9, 1],
                                 [6, 5, 8],
                                 [1, 2, 3],
                                 [4, 5, 0]],
                                [[0, 1, 2],
                                 [5, 6, 4],
                                 [6, 1, 2],
                                 [3, 4, 0]]]).astype(np.float64))
    k = Tensor(np.array([-1, 2]).astype(np.int32))
    expect = np.array([[[1, 6, 9, 7],
                        [4, 2, 5, 1],
                        [7, 5, 3, 8]],
                       [[6, 5, 1, 7],
                        [3, 1, 6, 2],
                        [7, 4, 2, 4]]]).astype(np.float64)
    matrixSetDiagV3 = NetMatrixSetDiagV3()
    output = matrixSetDiagV3(x, diagonal, k)
    assert (output.asnumpy() == expect).all()

