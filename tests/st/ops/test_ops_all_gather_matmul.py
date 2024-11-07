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
from typing import Callable, Optional, Union

from tests import mark_utils
from tests.st.ops.dynamic_shape import test_op_utils
from tests.st.utils import test_utils


@test_utils.run_with_cell
def small_ops_func(self_: ms.Tensor, x2: ms.Tensor, trans_x2: bool) -> tuple[ms.Tensor]:
    gather_out = ms.ops.AllGather()(self_)
    output = ms.ops.MatMul(False, trans_x2)(gather_out, x2)
    return output, gather_out


@test_utils.run_with_cell
def fusion_ops_func(self_: ms.Tensor, x2: ms.Tensor, group: str, world_size: int, bias: Optional[ms.Tensor], gather_index: int, gather_output: bool, comm_turn: int, trans_self: bool, trans_x2: bool) -> tuple[ms.Tensor]:
    return ms.ops.all_gather_matmul(self_, x2, group, world_size, bias, gather_index, gather_output, comm_turn, trans_self, trans_x2)


@mark_utils.arg_mark(
    plat_marks=['platform_ascend910b'],
    level_mark='level1',
    card_mark='allcards',
    essential_mark='unessential',
)
@pytest.mark.parametrize('mode, jit_level, gather_output', [
    pytest.param(ms.GRAPH_MODE, 'O0', False),
    pytest.param(ms.GRAPH_MODE, 'O0', True),
    pytest.param(ms.GRAPH_MODE, 'O1', False),
    pytest.param(ms.GRAPH_MODE, 'O1', True),
    pytest.param(ms.GRAPH_MODE, 'O2', True),
    pytest.param(ms.PYNATIVE_MODE, '', False),
    pytest.param(ms.PYNATIVE_MODE, '', True),
])
@pytest.mark.parametrize('dtype', [ms.float16, ms.bfloat16])
@pytest.mark.parametrize('x2_shape, trans_x2', [((256, 512), False), ((512, 256), True)])
def test_all_gather_matmul_normal(
    mode: int,
    jit_level: str,
    gather_output: bool,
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
    self_ = ms.Tensor(test_utils.generate_random_input((128, 256), np.float32)).type(dtype)
    x2 = ms.Tensor(test_utils.generate_random_input(x2_shape, np.float32)).type(dtype)
    # Q: Why use `numpy.random.randn` to generate a random `numpy.ndarray` and then convert it into a
    #    `mindspore.Tensor` instead of directly using `mindspore.ops.StandardNormal` to generate a random
    #    `mindspore.Tensor`?
    # A: Because `mindspore.ops.StandardNormal` does not support the random seed reproduction function on the Ascend
    #    backend, which is not conducive to reproducting results. Reference
    #    https://www.mindspore.cn/docs/zh-CN/master/api_python/ops/mindspore.ops.StandardNormal.html .

    expected_output, expected_gather_out = small_ops_func(self_, x2, trans_x2)
    group = ms.communication.GlobalComm.WORLD_COMM_GROUP
    world_size = ms.communication.get_group_size()
    actual_output, actual_gather_out = fusion_ops_func(self_, x2, group, world_size, None, 0, gather_output, 0, False, trans_x2)
    assert actual_output.isclose(expected_output, rtol=1e-03, atol=1e-03).all()
    if gather_output:
        assert actual_gather_out.isclose(expected_gather_out, rtol=1e-03, atol=1e-03).all()


def get_dynamic_func(group: str, world_size: int) -> Callable[[ms.Tensor, ms.Tensor, Optional[ms.Tensor], int, bool, int, bool, bool], tuple[ms.Tensor]]:
    def func(self_: ms.Tensor, x2: ms.Tensor, bias: Optional[ms.Tensor], gather_index: int, gather_output: bool, comm_turn: int, trans_self: bool, trans_x2: bool) -> tuple[ms.Tensor]:
        return ms.ops.all_gather_matmul(self_, x2, group, world_size, bias, gather_index, gather_output, comm_turn, trans_self, trans_x2)
    return func


@mark_utils.arg_mark(
    plat_marks=['platform_ascend910b'],
    level_mark='level1',
    card_mark='allcards',
    essential_mark='unessential',
)
def test_all_gather_matmul_dynamic():
    ms.communication.init()
    ms.set_context(device_target='Ascend')

    seed = ms.communication.get_rank()
    np.random.seed(seed)
    first_self = ms.Tensor(test_utils.generate_random_input((128, 256), np.float16))
    first_x2 = ms.Tensor(test_utils.generate_random_input((256, 512), np.float16))
    second_self = ms.Tensor(test_utils.generate_random_input((256, 512), np.float16))
    second_x2 = ms.Tensor(test_utils.generate_random_input((1024, 512), np.float16))
    inputs_seq = [
        [first_self, first_x2, None, 0, True, 0, False, False],
        [second_self, second_x2, None, 0, False, 0, False, True],
    ]

    group = ms.communication.GlobalComm.WORLD_COMM_GROUP
    world_size = ms.communication.get_group_size()
    dynamic_func = get_dynamic_func(group, world_size)
    test_op_utils.TEST_OP(dynamic_func, inputs_seq, '', disable_input_check=True, disable_yaml_check=True, disable_mode=['GRAPH_MODE'], disable_grad=True)
