# Copyright 2023 Huawei Technologies Co., Ltd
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
import mindspore.nn as nn
from mindspore import Tensor, context
from mindspore.ops import auto_generate as P
import mindspore.common.dtype as mstype
from mindspore import ops

from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP

class ArgminNet(nn.Cell):
    def construct(self, x, axis, out_type):
        return P.argmin_(x, axis, out_type)


def argmin_forward_func(x):
    return P.argmin_(x, -1, mstype.int32)

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [context.GRAPH_MODE])
def test_argmin(mode):
    """
    Feature: Test argmin op.
    Description: Test argmin.
    Expectation: the result match with expected result.
    """
    context.set_context(mode=mode)
    # context.set_context(pynative_synchronize=True)
    x_np = np.array([[1, 20, 5], [67, 8, 9], [130, 24, 15]], np.float32)
    x = Tensor(x_np)
    net = ArgminNet()
    input_args = (x, -1, mstype.int32)
    # forward:
    output = net(*input_args)
    expect_output = np.array([0, 1, 2]).astype(np.int32)
    assert np.allclose(output.asnumpy(), expect_output)
    # backward:
    output_grad = ops.grad(net)(*input_args)
    expect_grad = np.zeros_like(x_np)
    assert np.allclose(output_grad.asnumpy(), expect_grad)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [context.GRAPH_MODE])
def test_argmin_vmap(mode):
    """
    Feature: Test argmin op.
    Description: Test argmin vmap.
    Expectation: the result match with expected result.
    """
    context.set_context(mode=mode)
    x_batched = np.array([[5., 3., 4.], [2., 4., 3.], [3., 1., 4.]], dtype=np.float16)
    output_vmap = ops.vmap(argmin_forward_func, in_axes=0)(Tensor(x_batched))
    output_batched = []
    for x in x_batched:
        output_batched.append(argmin_forward_func(Tensor(x)).asnumpy())
    expect = np.stack(output_batched)
    assert np.allclose(output_vmap.asnumpy(), expect)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.env_onecard
@pytest.mark.skip(reason="To Do")
@pytest.mark.parametrize('mode', [context.GRAPH_MODE])
def test_argmin_dyn(mode):
    """
    Feature: Test argmin op.
    Description: Test argmin dynamic shape.
    Expectation: the result match with expected result.
    """
    t1 = Tensor([[1, 20], [67, 8]], mstype.float32)
    input_case1 = (t1, -1, mstype.int32)
    t2 = Tensor([[1, 20, 5], [67, 8, 9], [130, 24, 15]], mstype.float32)
    input_case2 = (t2, -1, mstype.int32)
    # nontensor_dynamic_type: The backends of this op are not currently supported.
    TEST_OP(P.argmin_, (input_case1, input_case2), nontensor_dynamic_type='None', dump_ir=True)
