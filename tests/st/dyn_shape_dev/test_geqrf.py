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
import numpy as np
import pytest
import test_utils

from mindspore import ops
import mindspore as ms


@test_utils.run_with_cell
def geqrf_forward_func(x):
    return ops.auto_generate.geqrf(x)


@test_utils.run_with_cell
def geqrf_dyn_shape_func(x):
    return ops.auto_generate.geqrf(x)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_geqrf_forward(mode):
    """
    Feature: Ops.
    Description: test op geqrf.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = ms.Tensor(np.array([[-2.0, -1.0], [1.0, 2.0]]).astype(np.float32))
    expect_out1 = np.array([[2.236068, 1.7888544],
                            [-0.236068, 1.3416407]])
    expect_out2 = np.array([1.8944271, 0.])
    out = geqrf_forward_func(x)
    print("out:", out)
    assert np.allclose(out[0].asnumpy(), expect_out1)
    assert np.allclose(out[1].asnumpy(), expect_out2)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_geqrf_vmap(mode):
    """
    Feature: test vmap function.
    Description: test geqrf op vmap.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    in_axes = -1
    x = ms.Tensor(np.array([[[[-2.0, -1.0], [1.0, 2.0]]]]).astype(np.float32))
    nest_vmap = ops.vmap(ops.vmap(
        geqrf_forward_func, in_axes=in_axes, out_axes=0), in_axes=in_axes, out_axes=0)
    out = nest_vmap(x)
    expect_out1 = np.array([[[[-2.00000000e+00]],
                             [[1.00000000e+00]]],
                            [[[-1.00000000e+00]],
                             [[2.00000000e+00]]]])
    expect_out2 = np.array([[[0.00000000e+00],
                             [0.00000000e+00]],
                            [[0.00000000e+00],
                             [0.00000000e+00]]])
    print("out:", out)
    assert np.allclose(out[0].asnumpy(), expect_out1)
    assert np.allclose(out[1].asnumpy(), expect_out2)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_geqrf_dynamic(mode):
    """
    Feature: test dynamic tensor and dynamic scalar of geqrf.
    Description: test dynamic tensor and dynamic scalar of geqrf.
    Expectation: expect correct result.
    """

    ms.context.set_context(mode=mode)
    x_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)
    test_cell = test_utils.to_cell_obj(geqrf_dyn_shape_func)
    test_cell.set_inputs(x_dyn)
    x = ms.Tensor(np.array([[-2.0, -1.0], [1.0, 2.0]]).astype(np.float32))
    expect_out1 = np.array([[2.236068, 1.7888544],
                            [-0.236068, 1.3416407]])
    expect_out2 = np.array([1.8944271, 0.])
    output = test_cell(x)
    assert np.allclose(output[0].asnumpy(), expect_out1, rtol=1e-4, atol=1e-4)
    assert np.allclose(output[1].asnumpy(), expect_out2, rtol=1e-4, atol=1e-4)
    x1 = ms.Tensor(
        np.array([[-2.0, -1.0, 3.2], [1.0, 2.0, 3.2]]).astype(np.float32))
    output1 = test_cell(x1)
    expect_out11 = np.array([[2.236068, 1.7888544, -1.43108308],
                             [-0.236068, 1.3416407, 4.29325056]])
    expect_out22 = np.array([1.8944271, 0.])
    assert np.allclose(output1[0].asnumpy(),
                       expect_out11, rtol=1e-4, atol=1e-4)
    assert np.allclose(output1[1].asnumpy(),
                       expect_out22, rtol=1e-4, atol=1e-4)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_geqrf_dynamic_rank(mode):
    """
    Feature: test dynamic rank tensor of geqrf.
    Description: test dynamic rank tensor of geqrf.
    Expectation: expect correct result.
    """

    ms.context.set_context(mode=mode)
    x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    test_cell = test_utils.to_cell_obj(geqrf_dyn_shape_func)
    test_cell.set_inputs(x_dyn)
    x = ms.Tensor(np.array([[-2.0, -1.0], [1.0, 2.0]]).astype(np.float32))
    expect_out1 = np.array([[2.236068, 1.7888544],
                            [-0.236068, 1.3416407]])
    expect_out2 = np.array([1.8944271, 0.])
    output = test_cell(x)
    assert np.allclose(output[0].asnumpy(), expect_out1, rtol=1e-4, atol=1e-4)
    assert np.allclose(output[1].asnumpy(), expect_out2, rtol=1e-4, atol=1e-4)
    x1 = ms.Tensor(
        np.array([[-2.0, -1.0, 3.2], [1.0, 2.0, 3.2]]).astype(np.float32))
    output1 = test_cell(x1)
    expect_out11 = np.array([[2.236068, 1.7888544, -1.43108308],
                             [-0.236068, 1.3416407, 4.29325056]])
    expect_out22 = np.array([1.8944271, 0.])
    assert np.allclose(output1[0].asnumpy(),
                       expect_out11, rtol=1e-4, atol=1e-4)
    assert np.allclose(output1[1].asnumpy(),
                       expect_out22, rtol=1e-4, atol=1e-4)
