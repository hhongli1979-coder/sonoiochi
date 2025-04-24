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
from mindspore import Tensor, context
from mindspore import ops, mint


def set_mode(mode):
    if mode == "KBK":
        context.set_context(mode=context.GRAPH_MODE, jit_config={"jit_level": "O0"})
    else:
        context.set_context(mode=context.PYNATIVE_MODE)


@test_utils.run_with_cell
#def matmul_add_forward_func(x, weight, bias, deqscale, residual, dequant, global_tokens, max_output_size):
#    return ops.auto_generate.all2all_allgather_gmm_(x, weight, bias, deqscale, residual, dequant, global_tokens, max_output_size)
def matmul_add_forward_func(x, weight, global_tokens, max_output_size):
    return ops.auto_generate.all2all_allgather_gmm_(x, weight, global_tokens, max_output_size)


@test_utils.run_with_cell
def matmul_add_golden_forward_func(x, weight, c):
    xt = mint.transpose(x, -1, -2)
    out = mint.matmul(xt, weight)
    return c + out


def generate_inputs(m, k, n, ep, local_ep, dtype=ms.float16):
    x_shape = (m, k)
    w_shape = (local_ep, k, n)
    bias_shape = (n)
    quant_shape = (m)
    global_shape = (ep, local_ep * ep)

    x = Tensor(np.random.randn(*x_shape), dtype=dtype)
    w = Tensor(np.random.randn(*w_shape), dtype=dtype)
    #bias = Tensor(np.random.randn(*bias_shape), dtype=dtype)
    #deqscale = Tensor(np.random.randn(*bias_shape))
    #residual = Tensor(np.random.randn(*bias_shape))
    #dequant = Tensor(np.random.randn(*quant_shape))
    global_tokens = Tensor(np.random.randn(*bias_shape), dtype=ms.int32)
    max_output_size = Tensor(np.random.randn(*quant_shape), dtype=ms.int32)
    return x, w, bias, deqscale, residual, dequant, global_tokens, max_output_size


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['KBK'])
def test_all2all_allgather_gmm_static(mode):
    """
    Feature: Ops
    Description: test op InplaceMatmulAdd
    Expectation: expect correct result.
    """
    set_mode(mode)

    x, w, bias, deqscale, residual, dequant, global_tokens, max_output_size = generate_inputs(10, 20, 8, 16, 2)

    #expect_forward_out = matmul_add_golden_forward_func(x, weight, c)
    #expect_forward_out = expect_forward_out.asnumpy()

    output_forward = matmul_add_forward_func(x, w, bias, deqscale, residual, dequant, global_tokens, max_output_size)
    print(output_forward)
    #loss = 1e-3
    #assert np.allclose(output_forward.asnumpy(), expect_forward_out, loss, loss)
