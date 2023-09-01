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
from mindspore import ops
import test_utils

@test_utils.run_with_cell
def split_v_forward_func(x, size_splits, split_dim, num_split):
    return ops.auto_generate.split_v(x, size_splits, split_dim, num_split)


@test_utils.run_with_cell
def split_v_backward_func(x, size_splits, split_dim, num_split):
    return ops.grad(split_v_forward_func, (0,))(x, size_splits, split_dim, num_split)

def split_v_dyn_shape_func(x, size_splits, split_dim, num_split):
    return ops.auto_generate.split_v(x, size_splits, split_dim, num_split)

class SplitVNet(nn.Cell):
    def __init__(self):
        super(SplitVNet, self).__init__()
        self.split_v = ops.SplitV()

    def construct(self, x, size_splits, split_dim, num_split):
        return self.split_v(x, size_splits, split_dim, num_split)

@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_split_v_forward(mode):
    """
    Feature: Ops.
    Description: Test split_v forward.
    Expectation: Correct results.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), ms.int32)
    out = split_v_forward_func(x, (2, 1), 0, 2)
    expect_out = (ms.Tensor(np.array([[1, 2, 3], [4, 5, 6]]), ms.int32),
                  ms.Tensor(np.array([[7, 8, 9]]), ms.int32))
    assert out == expect_out


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_split_v_backward(mode):
    """
    Feature: Ops.
    Description: Test split_v backward.
    Expectation: Correct results.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), ms.int32)
    out = split_v_backward_func(x, [2, 1], 0, 2)
    print("out:", out)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_split_v_dynamic(mode):
    """
    Feature: test dynamic tensor and dynamic scalar of split_v.
    Description: test dynamic tensor and dynamic scalar of split_v.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x_dyn1 = ms.Tensor(shape=None, dtype=ms.float32)
    expect_out1 = (ms.Tensor(np.array([[1, 2, 3], [4, 5, 6]]), ms.int32),
                  ms.Tensor(np.array([[7, 8, 9]]), ms.int32))
    x1 = ms.Tensor(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), ms.int32)
    test_cell = test_utils.to_cell_obj(split_v_dyn_shape_func)
    test_cell.set_inputs(x_dyn1, 0, 2)
    out1 = test_cell(x1)
    assert out1 == expect_out1
    x_dyn2 = ms.Tensor(shape=[None, None], dtype=ms.float32)
    expect_out2 = (ms.Tensor(np.array([[1, 2, 3], [4, 5, 6]]), ms.int32),
                  ms.Tensor(np.array([[7, 8, 9]]), ms.int32))
    x2 = ms.Tensor(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), ms.int32)
    test_cell.set_inputs(x_dyn2)
    out2 = test_cell(x2)
    assert out2 == expect_out2
