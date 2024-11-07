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

from tests.st.ops.dynamic_shape import test_op_utils
from tests.st.utils import test_utils


@test_utils.run_with_cell
def small_ops_func(self_: ms.Tensor, x2: ms.Tensor, trans_x2: bool) -> Union[ms.Tensor, tuple[ms.Tensor]]:
    matmul_out = ms.ops.MatMul(False, trans_x2)(self_, x2)
    return ms.ops.ReduceScatter()(matmul_out)


@test_utils.run_with_cell
def fusion_ops_func(self_: ms.Tensor, x2: ms.Tensor, group: str, world_size: int, reduce_op: str, bias: Optional[ms.Tensor], comm_turn: int, trans_self: bool, trans_x2: bool) -> Union[ms.Tensor, tuple[ms.Tensor]]:
    return ms.ops.matmul_reduce_scatter(self_, x2, group, world_size, reduce_op, bias, comm_turn, trans_self, trans_x2)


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
    self_ = ms.Tensor(test_utils.generate_random_input((1024, 256), np.float32)).type(dtype)
    x2 = ms.Tensor(test_utils.generate_random_input(x2_shape, np.float32)).type(dtype)
    # Q: Why use `numpy.random.randn` to generate a random `numpy.ndarray` and then convert it into a
    #    `mindspore.Tensor` instead of directly using `mindspore.ops.StandardNormal` to generate a random
    #    `mindspore.Tensor`?
    # A: Because `mindspore.ops.StandardNormal` does not support the random seed reproduction function on the Ascend
    #    backend, which is not conducive to reproduct results. Reference
    #    https://www.mindspore.cn/docs/zh-CN/master/api_python/ops/mindspore.ops.StandardNormal.html .

    expected_output = small_ops_func(self_, x2, trans_x2)
    group = ms.communication.GlobalComm.WORLD_COMM_GROUP
    world_size = ms.communication.get_group_size()
    reduce_op = ms.ops.ReduceOp.SUM
    actual_output = fusion_ops_func(self_, x2, group, world_size, reduce_op, None, 0, False, trans_x2)
    assert actual_output.isclose(expected_output, rtol=1e-03, atol=1e-03).all()


def get_dynamic_func(group: str, world_size: int) -> Callable[[ms.Tensor, ms.Tensor, Optional[ms.Tensor], str, int, bool, bool], ms.Tensor]:
    def func(self_: ms.Tensor, x2: ms.Tensor, reduce_op: str, bias: Optional[ms.Tensor], comm_turn: int, trans_self: bool, trans_x2: bool) -> tuple[ms.Tensor]:
        return ms.ops.matmul_reduce_scatter(self_, x2, group, world_size, reduce_op, bias, comm_turn, trans_self, trans_x2)
    return func


def test_matmul_reduce_scatter_dynamic():
    ms.communication.init()
    ms.set_context(device_target='Ascend')

    seed = ms.communication.get_rank()
    np.random.seed(seed)
    first_self = ms.Tensor(test_utils.generate_random_input((128, 256), np.float16))
    first_x2 = ms.Tensor(test_utils.generate_random_input((256, 512), np.float16))
    second_self = ms.Tensor(test_utils.generate_random_input((256, 512), np.float16))
    second_x2 = ms.Tensor(test_utils.generate_random_input((1024, 512), np.float16))
    reduce_op = ms.ops.ReduceOp.SUM
    inputs_seq = [
        [first_self, first_x2, reduce_op, None, 0, False, False],
        [second_self, second_x2, reduce_op, None, 0, False, True],
    ]

    group = ms.communication.GlobalComm.WORLD_COMM_GROUP
    world_size = ms.communication.get_group_size()
    dynamic_func = get_dynamic_func(group, world_size)
    test_op_utils.TEST_OP(dynamic_func, inputs_seq, '', disable_input_check=True, disable_yaml_check=True, disable_mode=['GRAPH_MODE'], disable_grad=True)
