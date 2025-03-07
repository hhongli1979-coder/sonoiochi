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
import mindspore.context as context
from mindspore import Tensor
from mindspore.common import dtype as mstype
from mindspore import nn

class RenormExt(nn.Cell):
    def construct(self, x, p, dim, maxnorm):
        return x.renorm(p, dim, maxnorm)


class Renorm(nn.Cell):
    def construct(self, x, p, axis, maxnorm):
        return x.renorm(p=p, axis=axis, maxnorm=maxnorm)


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

    renorm_ext = RenormExt()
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
    output = renorm_ext(input_x, p, dim, maxnorm).asnumpy()
    expect = np.array([[[-0.04326689, -0.12963407, -0.91076428, 0.40500277],
                        [-1.73052979, -0.11182603, 0.68192905, 0.26632982],
                        [-0.91991323, 1.40220726, 0.22769290, 0.26632982]],

                       [[-0.08766317, 0.68649733, 0.06521621, -1.44392288],
                        [0.35066000, -0.83256060, 1.47369897, -0.50845808],
                        [-0.16280825, -0.91655278, -0.69108242, -1.16218185]]]).astype(np.float32)
    assert np.allclose(output, expect)
    print("liuzihan debug test")
    renorm = Renorm()
    p = 2
    import pdb
    pdb.set_trace()
    output = renorm(input_x, p, dim, maxnorm)
    assert np.allclose(output, expect)
