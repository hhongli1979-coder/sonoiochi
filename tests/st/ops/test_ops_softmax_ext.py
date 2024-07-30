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
import mindspore as ms
from mindspore import Tensor, context
from mindspore import ops, mint


@test_utils.run_with_cell
def softmax_forward_func(x, dim=None, dtype=None):
    return mint.nn.functional.softmax(x, dim, dtype)


@test_utils.run_with_cell
def softmax_backward_func(x, dim=None, dtype=None):
    return ops.grad(softmax_forward_func, (0,))(x, dim, dtype)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_softmax_static(mode):
    """
    Feature: Ops
    Description: test op SoftmaxExt
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)
    logits = Tensor(np.array([1, 2, 3, 4, 5]).astype(np.float16))
    output = softmax_forward_func(logits, 0, ms.float32)
    expect_out = np.array(
        [0.01165623, 0.03168492, 0.08612854, 0.23412167, 0.6364086]
    ).astype(np.float32)
    assert np.allclose(output.asnumpy(), expect_out, 1e-04, 1e-04)

    x = Tensor(np.random.rand(10, 36, 12, 12).astype(np.float32))
    grads = softmax_backward_func(x, 0, ms.float16)
    expect_shape = (10, 36, 12, 12)
    assert grads.asnumpy().shape == expect_shape


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
def test_softmax_dynamic():
    """
    Feature: Ops
    Description: test op SoftmaxExt dynamic shape
    Expectation: expect correct result.
    """
    context.set_context(
        runtime_num_threads=1
    )  # multi-threads have none-initialized bug now.
    input_case1 = Tensor(np.random.randn(8, 30, 3), dtype=ms.float32)
    input_case2 = Tensor(np.random.randn(9, 4), dtype=ms.float32)
    TEST_OP(
        softmax_forward_func,
        [
            [input_case1, 0],
            [input_case2, -1],
        ],
        "softmax_ext",
        disable_input_check=True,
        disable_yaml_check=True
    )
