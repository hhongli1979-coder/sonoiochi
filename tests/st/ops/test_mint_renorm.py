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
from tests.st.utils import test_utils
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP

import numpy as np
import pytest

import mindspore as ms
import mindspore.mint as mint
import mindspore.context as context
from mindspore import Tensor
from mindspore.common import dtype as mstype


@test_utils.run_with_cell
def renorm_forward(input_x, p, dim, maxnorm):
    return mint.renorm(input_x, p, dim, maxnorm)


@test_utils.run_with_cell
def renorm_backward(input_x, p, dim, maxnorm):
    return ms.grad(renorm_forward, grad_position=(0))(input_x, p, dim, maxnorm)

@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("context_mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_net_2d_float32(context_mode):
    """
    Feature: mint ops remorn.
    Description: test renorm forward and backward float32.
    Expectation: expect correct result.
    """
    context.set_context(mode=context_mode, device_target="Ascend")
    if context_mode == ms.GRAPH_MODE:
        ms.set_context(jit_config={"jit_level": "O0"})

    input_np = np.array([[[-0.5938, -1.1094, -12.4375, 5.7500],
                          [-23.7500, -0.9570, 9.3125, 3.7812],
                          [-12.6250, 12.0000, 3.1094, 3.7812]],

                         [[-1.2031, 5.8750, 0.8906, -20.5000],
                          [4.8125, -7.1250, 20.1250, -7.2188],
                          [-2.2344, -7.8438, -9.4375, -16.5000]]]).astype(np.float32)
    p = 2.0
    dim = -1
    maxnorm = 2.0

    input_x = Tensor(input_np, mstype.float32)
    output = renorm_forward(input_x, p, dim, maxnorm).asnumpy()
    expect = np.array([[[-0.04326689, -0.12963407, -0.91076428, 0.40500277],
                        [-1.73052979, -0.11182603, 0.68192905, 0.26632982],
                        [-0.91991323, 1.40220726, 0.22769290, 0.26632982]],

                       [[-0.08766317, 0.68649733, 0.06521621, -1.44392288],
                        [0.35066000, -0.83256060, 1.47369897, -0.50845808],
                        [-0.16280825, -0.91655278, -0.69108242, -1.16218185]]]).astype(np.float32)

    assert np.allclose(output, expect)

    output_backward = renorm_backward(input_x, p, dim, maxnorm).asnumpy()
    expect_backward = np.array([[[0.07082032, 0.11722223, 0.08734432, 0.08596009],
                                 [-0.00889249, 0.11717118, 0.06265724, 0.08064439],
                                 [0.02940417, 0.11283094, 0.06969799, 0.08064439]],

                                [[0.06872287, 0.11488265, 0.07221641, 0.01508589],
                                 [0.08943095, 0.11923728, 0.05038464, 0.05094472],
                                 [0.06517272, 0.11947806, 0.08393920, 0.02588577]]]).astype(np.float32)

    assert np.allclose(output_backward, expect_backward)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize("context_mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_net_2d_float16(context_mode):
    """
    Feature: mint ops renorm.
    Description: test renorm forward and backward float16.
    Expectation: expect correct result.
    """
    context.set_context(mode=context_mode, device_target="Ascend")
    if context_mode == ms.GRAPH_MODE:
        ms.set_context(jit_config={"jit_level": "O0"})

    input_np = np.array([[[-0.5938, -1.1094, -12.4375, 5.7500],
                          [-23.7500, -0.9570, 9.3125, 3.7812],
                          [-12.6250, 12.0000, 3.1094, 3.7812]],

                         [[-1.2031, 5.8750, 0.8906, -20.5000],
                          [4.8125, -7.1250, 20.1250, -7.2188],
                          [-2.2344, -7.8438, -9.4375, -16.5000]]]).astype(np.float16)
    p = 2.0
    dim = 0
    maxnorm = 2.0

    input_x = Tensor(input_np, mstype.float16)
    output = renorm_forward(input_x, p, dim, maxnorm).asnumpy()
    expect = np.array([[[-0.03454590, -0.06451416, -0.72363281, 0.33447266],
                        [-1.38183594, -0.05566406, 0.54150391, 0.21997070],
                        [-0.73437500, 0.69824219, 0.18090820, 0.21997070]],

                       [[-0.06396484, 0.31225586, 0.04733276, -1.08984375],
                        [0.25585938, -0.37866211, 1.07031250, -0.38378906],
                        [-0.11877441, -0.41699219, -0.50195312, -0.87695312]]]).astype(np.float16)


    assert np.allclose(output, expect)

    output_backward = renorm_backward(input_x, p, dim, maxnorm).asnumpy()
    expect_backward = np.array([[[0.05776978, 0.05740356, 0.04974365, 0.06204224],
                                 [0.04211426, 0.05749512, 0.06445312, 0.06069946],
                                 [0.04962158, 0.06628418, 0.06024170, 0.06069946]],

                                [[0.05133057, 0.06204224, 0.05450439, 0.02209473],
                                 [0.06045532, 0.04235840, 0.08361816, 0.04220581],
                                 [0.04977417, 0.04125977, 0.03884888, 0.02815247]]]).astype(np.float16)
    print(output_backward)
    print(expect_backward)

    assert np.allclose(output_backward, expect_backward, rtol=1e-3, atol=1e-3)


@arg_mark(plat_marks=['platform_ascend910b', 'platform_ascend'], level_mark='level1', card_mark='onecard',
          essential_mark='essential')
def test_forward_dynamic_shape():
    """
    Feature: mint.renorm
    Description: Verify the result of renorm forward with dynamic shape
    Expectation: success
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    input_x1 = Tensor(np.random.randn(2, 3, 4, 5), mstype.float32)
    p1 = 2.0
    dim1 = -1
    maxnorm1 = 2.0

    input_x2 = Tensor(np.random.randn(2, 3), mstype.float32)
    p2 = 3.0
    dim2 = 1
    maxnorm2 = 5.0

    TEST_OP(renorm_forward, [[input_x1, p1, dim1, maxnorm1], [input_x2, p2, dim2, maxnorm2]], 'renorm', disable_mode=
            ['GRAPH_MODE'], disable_grad=True, disable_yaml_check=True)
