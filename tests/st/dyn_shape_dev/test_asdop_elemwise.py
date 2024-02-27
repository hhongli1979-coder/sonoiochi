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

""" Test euqal. """

import numpy as np
import pytest

import mindspore as ms
from mindspore import ops
import mindspore.ops.functional as F
import test_utils

def equal_func(x1, x2):
    return ops.auto_generate.equal(x1, x2)

def less_func(x1, x2):
    return ops.auto_generate.less(x1, x2)

def mul_func(x1, x2):
    return ops.auto_generate.mul(x1, x2)

def real_div_func(x1, x2):
    return ops.auto_generate.real_div(x1, x2)

@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_equal_forward_dynamic(mode):
    """
    Feature: test dynamic.
    Description: test op concat.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    x1_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)
    x2_dyn = ms.Tensor(shape=[None], dtype=ms.float32)

    test_cell = test_utils.to_cell_obj(equal_func)
    test_cell.set_inputs(x1_dyn, x2_dyn)
    x1_np = np.array([[1, 2, 3, 4], [5, 6, 7, 8]]).astype('float32')
    x2_np = np.array([1, 2, 3, 4]).astype('float32')
    x1 = ms.Tensor(x1_np, ms.float32)
    x2 = ms.Tensor(x2_np, ms.float32)
    out1 = test_cell(x1, x2)
    expect = x1_np == x2_np
    assert np.allclose(out1.asnumpy(), expect)

    x1_np_1 = np.array([[1, 2, 3], [5, 6, 7]]).astype('float32')
    x2_np_1 = np.array([1, 2, 3]).astype('float32')
    x1_1 = ms.Tensor(x1_np_1, ms.float32)
    x2_1 = ms.Tensor(x2_np_1, ms.float32)
    out1_1 = test_cell(x1_1, x2_1)
    expect_1 = x1_np_1==x2_np_1
    assert np.allclose(out1_1.asnumpy(), expect_1)


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_less_forward_dynamic(mode):
    """
    Feature: test dynamic.
    Description: test op concat.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    x1_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)
    x2_dyn = ms.Tensor(shape=[None], dtype=ms.float32)

    test_cell = test_utils.to_cell_obj(less_func)
    test_cell.set_inputs(x1_dyn, x2_dyn)
    x1_np = np.array([[1, 2, 3, 4], [5, 6, 7, 8]]).astype('float32')
    x2_np = np.array([1, 2, 3, 4]).astype('float32')
    x1 = ms.Tensor(x1_np, ms.float32)
    x2 = ms.Tensor(x2_np, ms.float32)
    out1 = test_cell(x1, x2)
    expect = x1_np < x2_np
    assert np.allclose(out1.asnumpy(), expect)

    x1_np_1 = np.array([[1, 2, 3], [5, 6, 7]]).astype('float32')
    x2_np_1 = np.array([1, 2, 3]).astype('float32')
    x1_1 = ms.Tensor(x1_np_1, ms.float32)
    x2_1 = ms.Tensor(x2_np_1, ms.float32)
    out1_1 = test_cell(x1_1, x2_1)
    expect_1 = x1_np_1 < x2_np_1
    assert np.allclose(out1_1.asnumpy(), expect_1)

@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_mul_forward_dynamic(mode):
    """
    Feature: test dynamic.
    Description: test op concat.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    x1_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)
    x2_dyn = ms.Tensor(shape=[None], dtype=ms.float32)

    test_cell = test_utils.to_cell_obj(mul_func)
    test_cell.set_inputs(x1_dyn, x2_dyn)
    x1_np = np.array([[1, 2, 3, 4], [5, 6, 7, 8]]).astype('float32')
    x2_np = np.array([1, 2, 3, 4]).astype('float32')
    x1 = ms.Tensor(x1_np, ms.float32)
    x2 = ms.Tensor(x2_np, ms.float32)
    out1 = test_cell(x1, x2)
    expect = x1_np * x2_np
    assert np.allclose(out1.asnumpy(), expect, rtol=1e-4, atol=1e-4)

    x1_np_1 = np.array([[1, 2, 3], [5, 6, 7]]).astype('float32')
    x2_np_1 = np.array([1, 2, 3]).astype('float32')
    x1_1 = ms.Tensor(x1_np_1, ms.float32)
    x2_1 = ms.Tensor(x2_np_1, ms.float32)
    out1_1 = test_cell(x1_1, x2_1)
    expect_1 = x1_np_1 * x2_np_1
    assert np.allclose(out1_1.asnumpy(), expect_1, rtol=1e-4, atol=1e-4)

@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_real_div_forward_dynamic(mode):
    """
    Feature: test dynamic.
    Description: test op concat.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    x1_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)
    x2_dyn = ms.Tensor(shape=[None], dtype=ms.float32)

    test_cell = test_utils.to_cell_obj(real_div_func)
    test_cell.set_inputs(x1_dyn, x2_dyn)
    x1_np = np.array([[1, 2, 3, 4], [5, 6, 7, 8]]).astype('float32')
    x2_np = np.array([1, 2, 3, 4]).astype('float32')
    x1 = ms.Tensor(x1_np, ms.float32)
    x2 = ms.Tensor(x2_np, ms.float32)
    out1 = test_cell(x1, x2)
    expect = x1_np / x2_np
    assert np.allclose(out1.asnumpy(), expect, rtol=1e-4, atol=1e-4)

    x1_np_1 = np.array([[1, 2, 3], [5, 6, 7]]).astype('float32')
    x2_np_1 = np.array([1, 2, 3]).astype('float32')
    x1_1 = ms.Tensor(x1_np_1, ms.float32)
    x2_1 = ms.Tensor(x2_np_1, ms.float32)
    out1_1 = test_cell(x1_1, x2_1)
    expect_1 = x1_np_1 / x2_np_1
    assert np.allclose(out1_1.asnumpy(), expect_1, rtol=1e-4, atol=1e-4)