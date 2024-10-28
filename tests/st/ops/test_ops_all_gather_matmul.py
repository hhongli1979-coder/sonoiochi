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
def small_ops_func(x1: ms.Tensor, x2: ms.Tensor, trans_x2: bool, return_gather_out: bool):
    gather_out = ms.ops.AllGather()(x1)
    output = ms.ops.MatMul(False, trans_x2)(gather_out, x2)
    return output, gather_out if return_gather_out else output


@test_utils.run_with_cell
def fusion_ops_func(x1: ms.Tensor, x2: ms.Tensor, bias, trans_x1, trans_x2: bool, group, rank_size, gather_index, comm_turn, stream_mode, return_gather_out: bool):
    output, gather_out = ms.mint.all_gather_matmul(x1, x2, bias, trans_x1, trans_x2, group, rank_size, gather_index, comm_turn, stream_mode)
    return output, gather_out if return_gather_out else output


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
@pytest.mark.parametrize('return_gather_out', [False, True])
def test_all_gather_matmul_normal(
    mode: int,
    jit_level: str,
    dtype: ms._c_expression.typing,
    x2_shape: tuple[int],
    trans_x2: bool,
    return_gather_out: bool,
) -> None:
    ms.communication.init()
    ms.set_context(mode=mode, device_target='Ascend')
    if mode == ms.GRAPH_MODE:
        ms.set_context(jit_config={'jit_level': jit_level})

    seed = ms.communication.get_rank()
    np.random.seed(seed)
    x1 = ms.Tensor(test_utils.generate_random_input((128, 256), np.float32)).type(dtype)
    x2 = ms.Tensor(test_utils.generate_random_input(x2_shape, np.float32)).type(dtype)
    # Q: Why use `numpy.random.randn` to generate a random `numpy.ndarray` and then convert it into a
    #    `mindspore.Tensor` instead of directly using `mindspore.ops.StandardNormal` to generate a random
    #    `mindspore.Tensor`?
    # A: Because `mindspore.ops.StandardNormal` does not support the random seed reproduction function on the Ascend
    #    backend, which is not conducive to reproducting results. Reference
    #    https://www.mindspore.cn/docs/zh-CN/master/api_python/ops/mindspore.ops.StandardNormal.html .

    small_ops_grad_fn = ms.value_and_grad(small_ops_func, grad_position=(0, 1))
    output, (expect_x1_grad, expect_x2_grad) = small_ops_grad_fn(x1, x2, trans_x2, return_gather_out)
    if return_gather_out:
        expect_output, expect_gather_out = output
    else:
        expect_output = output[0]

    fusion_ops_grad_fn = ms.value_and_grad(fusion_ops_func, grad_position=(0, 1))
    group = ms.communication.GlobalComm.WORLD_COMM_GROUP
    rank_size = ms.communication.get_group_size()
    output, (actual_x1_grad, actual_x2_grad) = fusion_ops_grad_fn(x1, x2, None, False, trans_x2, group, rank_size, 0, 0, 1, return_gather_out)
    if return_gather_out:
        actual_output, actual_gather_out = output
    else:
        actual_output = output[0]

    assert actual_output.isclose(expect_output, rtol=0.005, atol=0.005).all()
    if return_gather_out:
        assert actual_gather_out.isclose(expect_gather_out, rtol=0.005, atol=0.005).all()
    assert actual_x1_grad.isclose(expect_x1_grad, rtol=0.005, atol=0.005).all()
    assert actual_x2_grad.isclose(expect_x2_grad, rtol=0.005, atol=0.005).all()
