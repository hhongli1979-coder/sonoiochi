# Copyright 2025 Huawei Technologies Co., Ltd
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
from mindspore import Tensor
from mindspore import ops, context, mint
from mindspore.device_context.cpu.op_tuning import threads_num


@test_utils.run_with_cell
def multilabel_soft_margin_loss_forward_func(input_x, target, weight=None, reduction="mean"):
    return mint.nn.functional.multilabel_soft_margin_loss(input_x, target, weight, reduction)


@test_utils.run_with_cell
def multilabel_soft_margin_loss_backward_func(input_x, target, weight=None, reduction="mean"):
    return ops.grad(multilabel_soft_margin_loss_forward_func, (0,))(input_x, target, weight, reduction)


def set_context(mode):
    if mode == context.GRAPH_MODE:
        context.set_context(mode=mode, jit_config={"jit_level": "O0"})
    else:
        context.set_context(mode=mode)


def compare_result(actual, expected):
    diff = abs(actual.asnumpy() - expected)
    error = np.ones(shape=expected.shape) * 1.0e-4
    assert np.all(diff < error)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.parametrize("mode", [context.PYNATIVE_MODE, ms.GRAPH_MODE])
def test_multilabel_soft_margin_loss(mode):
    """
    Feature: Ops
    Description: test op avg_pool1d
    Expectation: expect correct result.
    """
    set_context(mode)
    input_x = Tensor(np.array([[-1.0459, 7.1984, -18.1847, -1.4128, -10.6807],
                               [-3.5300, 14.5506, 3.5729, -1.4509, -18.4536],
                               [3.3068, 10.5899, -1.2154, -8.9516, -2.9720],
                               [-8.6000, 7.2262, 8.4625, -2.2109, -8.7613]]).astype(np.float32))
    y = mint.ones_like(input_x)
    weight = Tensor(np.array([1, 2, 3, 4, 5]).astype(np.float32))
    out = multilabel_soft_margin_loss_forward_func(input_x, y, weight, "none")

    expected = np.array([23.16580582, 20.51115036, 11.07560539, 12.33383179]).astype(np.float32)
    compare_result(out, expected)

    grad = multilabel_soft_margin_loss_backward_func(input_x, y, weight, "mean")
    expected = np.array(
                        [[-3.69993411e-02, -7.47222512e-05, -1.50000006e-01, -1.60841450e-01, -2.49994248e-01],
                         [-4.85764705e-02, -4.79462301e-08, -4.09615180e-03, -1.62027389e-01, -2.50000000e-01],
                         [-1.76693243e-03, -2.51683036e-06, -1.15687951e-01, -1.99974105e-01, -2.37823263e-01],
                         [-4.99907993e-02, -7.26750659e-05, -3.16798178e-05, -1.80244818e-01, -2.49960840e-01]]
                        ).astype(np.float32)
    compare_result(grad, expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_multilabel_soft_margin_loss_dynamic():
    """
    Feature: test dynamic by TEST_OP.
    Description: test op AvgPool1D.
    Expectation: expect AvgPool1D result.
    """
    threads_num(1)
    input_case1 = Tensor(np.random.randn(10, 60), dtype=ms.float32)
    targegt_case1 = Tensor(np.random.randn(10, 60), dtype=ms.float32)

    input_case2 = Tensor(np.random.randn(5, 20), dtype=ms.float32)
    targegt_case2 = Tensor(np.random.randn(5, 20), dtype=ms.float32)
    TEST_OP(
        multilabel_soft_margin_loss_forward_func,
        [
            [input_case1, targegt_case1, None, "none"],
            [input_case2, targegt_case2, None, "sum"],
        ],
        'multilabel_soft_margin_loss', disable_input_check=True, disable_mode=['GRAPH_MODE', 'GRAPH_MODE_O0'],
    )
