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
from tests.st.utils import test_utils
from mindspore import ops
from mindspore import Tensor
import mindspore as ms

ms.context.set_context(ascend_config={"precision_mode": "force_fp32"})

@test_utils.run_with_cell
def fmax_forward_func(x, y):
    return ops.fmax(x, y)

@test_utils.run_with_cell
def fmax_backward_func(x, y):
    return ops.grad(fmax_forward_func, (0, 1))(x, y)

@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_with_On
def test_fmax_forward(mode):
    """
    Feature: Ops.
    Description: test op fmax.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = Tensor(np.array([1, 2, 3]).astype('float32'))
    y = Tensor(np.array([2, 1, 4]).astype('float32'))
    out = fmax_forward_func(x, y)
    expect = np.fmax(x.asnumpy(), y.asnumpy())
    assert np.allclose(out.asnumpy(), expect)

@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_with_On
def test_fmax_backward(mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op fmax.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = Tensor(np.array([1, 2, 3]).astype('float32'))
    y = Tensor(np.array([2, 1, 4]).astype('float32'))
    grads = fmax_backward_func(x, y)
    expect = np.array([0, 0, 1]).astype('float32')
    assert np.allclose(grads[0].asnumpy(), expect)
    expect = np.array([1, 0, 0]).astype('float32')
    assert np.allclose(grads[1].asnumpy(), expect) 
