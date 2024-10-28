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

import mindspore as ms
import numpy as np
import pytest

from tests import mark_utils
from tests.st.utils import test_utils


@test_utils.run_with_cell
def small_ops_func(x1: ms.Tensor, x2: ms.Tensor, trans_x2: bool):
    matmul_out = ms.ops.MatMul(False, trans_x2)(x1, x2)
    return ms.ops.ReduceScatter()(matmul_out)


@test_utils.run_with_cell
def fusion_ops_func(x1: ms.Tensor, x2: ms.Tensor, bias, trans_x1, trans_x2: bool, group, rank_size, reduce_op, comm_turn, stream_mode):
    return ms.mint.matmul_reduce_scatter(x1, x2, bias, trans_x1, trans_x2, group, rank_size, reduce_op, comm_turn, stream_mode)


@mark_utils.arg_mark(
    plat_marks=['platform_ascend910b'],
    level_mark='level2',
    card_mark='allcards',
    essential_mark='unessential',
)
@pytest.mark.parametrize('mode, jit_level', [
    pytest.param(ms.GRAPH_MODE, 'O0'),
    pytest.param(ms.GRAPH_MODE, 'O1'),
    pytest.param(ms.GRAPH_MODE, 'O2'),
    pytest.param(ms.PYNATIVE_MODE, ''),
])
@pytest.mark.parametrize('dtype', [ms.float16, ms.bfloat16])
@pytest.mark.parametrize('x2_shape, trans_x2', [((256, 512), False), ((512, 256), True)])
def test_matmul_reduce_scatter(
    mode: int,
    jit_level: str,
    dtype: ms._c_expression.typing,
    x2_shape: tuple[int],
    trans_x2: bool,
) -> None:
    ms.communication.init()
    ms.set_context(mode=mode, device_target='Ascend')
    if mode == ms.GRAPH_MODE:
        ms.set_context(jit_config={'jit_level': jit_level})

    seed = ms.communication.get_rank()
    np.random.seed(seed)
    x1 = ms.Tensor(test_utils.generate_random_input((1024, 256), np.float32)).type(dtype)
    x2 = ms.Tensor(test_utils.generate_random_input(x2_shape, np.float32)).type(dtype)
    # Q: Why use `numpy.random.randn` to generate a random `numpy.ndarray` and then convert it into a
    #    `mindspore.Tensor` instead of directly using `mindspore.ops.StandardNormal` to generate a random
    #    `mindspore.Tensor`?
    # A: Because `mindspore.ops.StandardNormal` does not support the random seed reproduction function on the Ascend
    #    backend, which is not conducive to reproduct results. Reference
    #    https://www.mindspore.cn/docs/zh-CN/master/api_python/ops/mindspore.ops.StandardNormal.html .

    small_ops_grad_fn = ms.value_and_grad(small_ops_func, grad_position=(0, 1))
    expect_output, (expect_x1_grad, expect_x2_grad) = small_ops_grad_fn(x1, x2, trans_x2)

    fusion_ops_grad_fn = ms.value_and_grad(fusion_ops_func, grad_position=(0, 1))
    group = ms.communication.GlobalComm.WORLD_COMM_GROUP
    rank_size = ms.communication.get_group_size()
    actual_output, (actual_x1_grad, actual_x2_grad) = fusion_ops_grad_fn(x1, x2, None, False, trans_x2, group, rank_size, ms.ops.ReduceOp.SUM, 0, 1)

    assert actual_output.isclose(expect_output, rtol=1e-03, atol=1e-03).all()
    assert actual_x1_grad.isclose(expect_x1_grad, rtol=1e-03, atol=1e-03).all()
    assert actual_x2_grad.isclose(expect_x2_grad, rtol=1e-03, atol=1e-03).all()
