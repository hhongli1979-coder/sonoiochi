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
import mindspore as ms
from mindspore import ops, nn
from mindspore import Tensor, context
from mindspore.common.api import _pynative_executor
import test_utils
from tests.mark_utils import arg_mark


@test_utils.run_with_cell
def zeros_forward_func(size, dtype):
    return ops.zeros(size, dtype)


@test_utils.run_with_cell
def zeros_backward_func(size, dtype):
    return ms.grad(zeros_forward_func, (0,))(size, dtype)


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_zeros_tensor_api(mode):
    """
    Feature: test zeros operator
    Description: test zeros forward tensor api
    Expectation: success
    """
    context.set_context(mode=mode)
    x = Tensor([1], ms.int32)
    size = (2, 3)
    zeros_output = x.new_zeros(size, ms.float32)
    expect_output = np.zeros(size, np.float32)
    assert np.allclose(zeros_output.asnumpy(), expect_output)


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_zeros_forward(mode):
    """
    Feature: test zeros operator
    Description: test zeros forward with pyboost
    Expectation: success
    """
    context.set_context(mode=mode)
    size = (2, 3)
    zeros_output = zeros_forward_func(size, ms.float32)
    expect_output = np.zeros(size, np.float32)
    assert np.allclose(zeros_output.asnumpy(), expect_output)


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_zeros_backward(mode):
    """
    Feature: test zeros operator
    Description: test zeros backward
    Expectation: success
    """
    context.set_context(mode=mode)
    size = Tensor(np.array([2, 3]).astype(np.int64))
    zeros_output = zeros_backward_func(size, ms.float64)
    expect_output = [0, 0]
    assert np.allclose(zeros_output.asnumpy(), expect_output)


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_func
def test_zeros_forward_dynamic_shape(context_mode):
    """
    Feature: zeros ops.
    Description: test ops zeros with dynamic shape tensor input.
    Expectation: output the right result.
    """
    context.set_context(mode=context_mode)
    size_dyn = Tensor(shape=[None], dtype=ms.int64)
    test_cell = test_utils.to_cell_obj(ops.zeros)
    test_cell.set_inputs(size_dyn, ms.int32)
    size = Tensor(np.array([2, 3]).astype(np.int64))
    out = test_cell(size, ms.int32)
    expect_output = np.zeros(size, np.int32)
    assert np.allclose(out.asnumpy(), expect_output)

    size = Tensor(np.array([3, 4]).astype(np.int64))
    out = test_cell(size, ms.int32)
    expect_output = np.zeros(size, np.int32)
    assert np.allclose(out.asnumpy(), expect_output)


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_func
def test_zeros_forward_dynamic_rank(context_mode):
    """
    Feature: zeros ops.
    Description: test ops zeros with dynamic shape tensor input.
    Expectation: output the right result.
    """
    context.set_context(mode=context_mode)
    size_dyn = Tensor(shape=None, dtype=ms.int64)
    test_cell = test_utils.to_cell_obj(ops.zeros)
    test_cell.set_inputs(size_dyn, ms.int32)
    size = Tensor(np.array([2, 3]).astype(np.int64))
    out = test_cell(size, ms.int32)
    expect_output = np.zeros(size, np.int32)
    assert np.allclose(out.asnumpy(), expect_output)

    with pytest.raises((TypeError, ValueError)):
        size = Tensor(np.array([[2, 3], [4, 5]]).astype(np.int64))
        _ = test_cell(size, ms.int32)
        _pynative_executor.sync()


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_func
def test_zeros_backward_dynamic_shape(context_mode):
    """
    Feature: zeros ops.
    Description: test ops zeros with dynamic shape tensor input.
    Expectation: output the right result.
    """
    context.set_context(mode=context_mode)
    size_dyn = Tensor(shape=[None], dtype=ms.int64)
    test_cell = test_utils.to_cell_obj(ms.grad(ops.zeros, (0,)))
    test_cell.set_inputs(size_dyn, ms.int32)
    size = Tensor(np.array([2, 3]).astype(np.int64))
    out = test_cell(size, ms.int32)
    expect_output = [0, 0]
    assert np.allclose(out.asnumpy(), expect_output)

    size = Tensor(np.array([2, 3, 4]).astype(np.int64))
    out = test_cell(size, ms.int32)
    expect_output = [0, 0, 0]
    assert np.allclose(out.asnumpy(), expect_output)


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux'],
          level_mark='level1',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize("context_mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_func
def test_zeros_backward_dynamic_rank(context_mode):
    """
    Feature: zeros ops.
    Description: test ops zeros with dynamic shape tensor input.
    Expectation: output the right result.
    """
    context.set_context(mode=context_mode)
    size_dyn = Tensor(shape=None, dtype=ms.int64)
    test_cell = test_utils.to_cell_obj(ms.grad(ops.zeros, (0,)))
    test_cell.set_inputs(size_dyn, ms.int32)
    size = Tensor(np.array([2, 3]).astype(np.int64))
    out = test_cell(size, ms.int32)
    expect_output = [0, 0]
    assert np.allclose(out.asnumpy(), expect_output)

    with pytest.raises((TypeError, ValueError)):
        size = Tensor(np.array([[2, 3], [4, 5]]).astype(np.int64))
        _ = test_cell(size, ms.int32)
        _pynative_executor.sync()


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux', 'cpu_windows', 'cpu_macos'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'kbk', 'ge'])
def test_zeros_api_overload(mode):
    """
    Feature: test zeros function overload
    Description: test zeros forward function api overload
    Expectation: success
    """

    class ZerosSeqNet(nn.Cell):
        def __init__(self):
            super(ZerosSeqNet, self).__init__()
            self.op = ms.mint.zeros

        def construct(self, size, dtype=None):
            out1 = self.op(*size, dtype=dtype)
            out2 = self.op(size, dtype=dtype)
            return out1, out2

    if mode == "kbk":
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level='O0')
    elif mode == 'ge':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level='O2')
    else:
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    ops_zeros_out = zeros_forward_func((2, 3), ms.float16)
    mint_zeros_out = ZerosSeqNet()((2, 3), ms.float16)
    expect_output = np.zeros((2, 3), np.float16)
    assert np.allclose(ops_zeros_out.asnumpy(), expect_output)
    assert np.allclose(mint_zeros_out[0].asnumpy(), expect_output)
    assert np.allclose(mint_zeros_out[1].asnumpy(), expect_output)
    assert ops_zeros_out.dtype == ms.float16
    assert mint_zeros_out[0].dtype == ms.float16
    assert mint_zeros_out[1].dtype == ms.float16

    ops_zeros_out = zeros_forward_func(2, ms.bool_)
    mint_zeros_out = ZerosSeqNet()((2,), ms.bool_)
    expect_output = np.zeros(2, np.bool_)
    assert np.allclose(ops_zeros_out.asnumpy(), expect_output)
    assert np.allclose(mint_zeros_out[0].asnumpy(), expect_output)
    assert np.allclose(mint_zeros_out[1].asnumpy(), expect_output)
    assert ops_zeros_out.dtype == ms.bool_
    assert mint_zeros_out[0].dtype == ms.bool_
    assert mint_zeros_out[1].dtype == ms.bool_
