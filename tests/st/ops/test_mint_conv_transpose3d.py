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
import pytest
import numpy as np
from tests.st.utils import test_utils
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.mark_utils import arg_mark

import mindspore as ms
from mindspore import Tensor, context
from mindspore import mint


@test_utils.run_with_cell
def conv_transpose3d_forward_func(x,
                                  weight,
                                  bias,
                                  stride=1,
                                  padding=0,
                                  output_padding=0,
                                  groups=1,
                                  dilation=1):
    return mint.nn.functional.conv_transpose3d(x, weight, bias, stride,
                                               padding, output_padding, groups,
                                               dilation)


@test_utils.run_with_cell
def conv_transpose3d_backward_func(x,
                                   weight,
                                   bias,
                                   stride=1,
                                   padding=0,
                                   output_padding=0,
                                   groups=1,
                                   dilation=1):
    return ms.grad(conv_transpose3d_forward_func,
                   (0, 1, 2))(x, weight, bias, stride, padding, output_padding,
                              groups, dilation)


def set_mode(mode):
    """
    set mode
    """
    if mode == "KBK":
        context.set_context(mode=context.GRAPH_MODE,
                            jit_config={"jit_level": "O0"})
    else:
        context.set_context(mode=context.PYNATIVE_MODE)


@pytest.mark.parametrize("mode", ["KBK", "PYBOOST"])
def test_conv_transpose3d_hf32(mode):
    """
    Feature: ConvTranspose3D
    Description: test hf32 with mint.nn.functional.conv_transpose3d
    Expectation: expect correct result.
    """
    set_mode(mode)
    x = np.array([[[[[-2.1694, -1.3791], [-0.0089, 0.9504]],
                    [[-0.0477, -1.1006], [-0.1690,
                                          -0.3284]]]]]).astype(np.float32)
    x = Tensor(x)
    w = np.array([[[[[-0.4589, 0.3898], [-0.5431, 0.7740]],
                    [[0.1970, 0.5956], [1.5696, 1.7014]]],
                   [[[2.1147, -1.3167], [0.1670, 0.0607]],
                    [[0.4225, -2.0230], [-0.4704,
                                         0.6186]]]]]).astype(np.float32)
    w = Tensor(w)
    b = Tensor(np.array([0.2661, 1.6443]).astype(np.float32))

    expect_out = np.array([[[[[1.2616e+00, 5.3241e-02, -2.7149e-01],
                              [1.4485e+00, -1.1035e+00, -4.3082e-01],
                              [2.7098e-01, -2.5692e-01, 1.0018e+00]],
                             [[-1.3933e-01, -8.1125e-01, -9.8434e-01],
                              [-3.0372e+00, -4.7620e+00, -2.4941e+00],
                              [3.4396e-01, 1.7903e+00, 1.6290e+00]],
                             [[2.5675e-01, 2.0902e-02, -3.8939e-01],
                              [1.5795e-01, -1.7079e+00, -1.8020e+00],
                              [9.3669e-04, -5.3676e-01, -2.9256e-01]]],
                            [[[-2.9434e+00, 1.5842e+00, 3.4602e+00],
                              [1.2633e+00, 3.3039e+00, 3.0919e-01],
                              [1.6428e+00, 1.8025e+00, 1.7020e+00]],
                             [[6.2693e-01, 3.1857e+00, 5.8834e+00],
                              [2.2957e+00, 7.1197e-01, -7.6589e-01],
                              [1.6203e+00, 1.1267e+00, 2.2123e+00]],
                             [[1.6242e+00, 1.2759e+00, 3.8708e+00],
                              [1.5954e+00, 2.3356e+00, 1.6278e+00],
                              [1.7238e+00, 1.6943e+00,
                               1.4412e+00]]]]]).astype(np.float32)
    expect_out = np.reshape(expect_out, (1, 2, 3, 3, 3))
    expect_dx = np.array([3.799] * 8).astype(np.float32)
    expect_dx = np.reshape(expect_dx, (1, 1, 2, 2, 2))
    expect_dw = np.array([-4.2527] * 16).astype(np.float32)
    expect_dw = np.reshape(expect_dw, (1, 2, 2, 2, 2))
    expect_db = np.array([27., 27.]).astype(np.float32)

    out = conv_transpose3d_forward_func(x, w, b)
    dx, dw, db = conv_transpose3d_backward_func(x, w, b)
    loss = 1e-3
    assert np.allclose(out.asnumpy(), expect_out, loss, loss)
    assert np.allclose(dx.asnumpy(), expect_dx, loss, loss)
    assert np.allclose(dw.asnumpy(), expect_dw, loss, loss)
    assert np.allclose(db.asnumpy(), expect_db, loss, loss)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
def test_conv_transpose3d_dynamic():
    """
    Feature: Ops
    Description: test op conv_transpose3d dynamic shape
    Expectation: expect correct result.
    """
    context.set_context(
        runtime_num_threads=1)  # multi-threads have none-initialized bug now.
    # test case 1
    x = Tensor(np.random.randn(1, 4, 5, 5, 5), dtype=ms.float32)
    w = Tensor(np.random.randn(4, 8, 3, 3, 3), dtype=ms.float32)
    b = Tensor(np.random.randn(8), dtype=ms.float32)
    stride = (1, 1, 1)
    padding = (0, 0, 0)
    output_padding = (0, 0, 0)
    groups = 1
    dilation = (1, 1, 1)
    input_case1 = [x, w, b, stride, padding, output_padding, groups, dilation]
    # test case 2
    x = Tensor(np.random.randn(4, 10, 20, 15), dtype=ms.float32)
    w = Tensor(np.random.randn(4, 10, 12, 6, 6), dtype=ms.float32)
    b = Tensor(np.random.randn(20), dtype=ms.float32)
    stride = (4, 3, 2)
    padding = (2, 3, 2)
    output_padding = (1, 0, 1)
    groups = 2
    dilation = (1, 2, 1)
    input_case2 = [x, w, b, stride, padding, output_padding, groups, dilation]
    TEST_OP(
        conv_transpose3d_forward_func,
        [input_case1, input_case2],
        "conv_transpose3d",
        disable_mode=[
            "GRAPH_MODE",
        ],
        disable_input_check=True,
    )
