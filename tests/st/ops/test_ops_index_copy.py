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
import numpy as np
import pytest
import mindspore as ms
from mindspore import mint
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    return np.random.random(shape).astype(dtype)


def index_copy_forward_func(input_x, dim, index, source):
    return mint.index_copy(input_x, dim, index, source)


def index_copy_backward_func(input_x, dim, index, source):
    grad_fn = ms.grad(index_copy_forward_func, (0, 3))
    return grad_fn(input_x, dim, index, source)


def generate_expect_forward_output(input_np, dim, index_np, source_np):
    if dim < 0:
        dim += input_np.ndim
    output = np.copy(input_np)
    np.put_along_axis(output, np.expand_dims(index_np, axis=tuple(range(1, output.ndim))), source_np, axis=dim)
    return output

def index_copy_tensor_forward_func(input_x, dim, index, source):
    return input_x.index_copy(dim, index, source)

@arg_mark(plat_marks=['platform_ascend910b', 'platform_ascend'], level_mark='level1', card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_func_index_copy_tensor_normal(context_mode):
    """
    Feature: tensor.index_copy
    Description: Verify the result of index_copy
    Expectation: success
    """
    ms.context.set_context(mode=context_mode)
    if context_mode == ms.GRAPH_MODE:
        ms.set_context(jit_level='O0')

    input_np = generate_random_input((4, 6), np.float32)
    dim = 0
    index_np = np.array([0, 3, 1]).astype(np.int32)
    source_np = generate_random_input((3, 6), np.float32)
    output = index_copy_tensor_forward_func(ms.Tensor(input_np), dim, ms.Tensor(index_np), ms.Tensor(source_np))
    expect = generate_expect_forward_output(input_np, dim, index_np, source_np)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)


@arg_mark(plat_marks=['platform_ascend910b', 'platform_ascend'], level_mark='level1', card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_func_index_copy_normal(context_mode):
    """
    Feature: mint.index_copy
    Description: Verify the result of mint.index_copy
    Expectation: success
    """
    ms.context.set_context(mode=context_mode)
    if context_mode == ms.GRAPH_MODE:
        ms.set_context(jit_level='O0')

    input_np = generate_random_input((4, 6), np.float32)
    dim = 0
    index_np = np.array([0, 3, 1]).astype(np.int32)
    source_np = generate_random_input((3, 6), np.float32)
    output = index_copy_forward_func(ms.Tensor(input_np), dim, ms.Tensor(index_np), ms.Tensor(source_np))
    expect = generate_expect_forward_output(input_np, dim, index_np, source_np)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)

    input_np1 = np.arange(24).reshape(4, 6).astype(np.float32)
    index_np1 = np.array([0, 3, 1]).astype(np.int32)
    source_np1 = np.random.random((3, 6)).astype(np.float32)
    grad = index_copy_backward_func(ms.Tensor(input_np1), 0, ms.Tensor(index_np1), ms.Tensor(source_np1))

    expect1 = np.array([[0., 0., 0., 0., 0., 0.],
                        [0., 0., 0., 0., 0., 0.],
                        [1., 1., 1., 1., 1., 1.],
                        [0., 0., 0., 0., 0., 0.]]).astype(np.float32)
    expect2 = np.ones(source_np1.shape)
    x1_grad = grad[0].asnumpy()
    x2_grad = grad[-1].asnumpy()
    np.testing.assert_allclose(x1_grad, expect1, rtol=1e-3)
    np.testing.assert_allclose(x2_grad, expect2, rtol=1e-3)


@arg_mark(plat_marks=['platform_ascend910b', 'platform_ascend'], level_mark='level1', card_mark='onecard',
          essential_mark='unessential')
def test_func_index_copy_dynamic():
    """
    Feature: Test index_copy with dynamic shape in graph mode using TEST_OP.
    Description: call mint.index_copy with valid input, dim, index, and source.
    Expectation: return the correct value.
    """
    input1 = ms.Tensor(generate_random_input((4, 6), np.float32)).astype(ms.float32)
    index1 = ms.Tensor(np.array([0, 3, 1]), dtype=ms.int32)
    source1 = ms.Tensor(generate_random_input((3, 6), np.float32)).astype(ms.float32)

    input2 = ms.Tensor(generate_random_input((4, 6), np.float32)).astype(ms.float32)
    index2 = ms.Tensor(np.array([0, 1, 2]), dtype=ms.int32)
    source2 = ms.Tensor(generate_random_input((3, 6), np.float32)).astype(ms.float32)

    TEST_OP(mint.index_copy, [[input1, 0, index1, source1], [input2, 0, index2, source2]], 'index_copy',
            disable_input_check=True, disable_mode=['GRAPH_MODE'], dump_ir=True, debug_info=False)
    