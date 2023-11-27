# Copyright 2022 Huawei Technologies Co., Ltd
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

import mindspore.context as context
import mindspore.nn as nn
import mindspore as ms
from mindspore import Tensor
from mindspore.ops import functional as F
from mindspore.ops.operations import _grad_ops as G


class NetUpsampleNearest3DGrad(nn.Cell):

    def __init__(self):
        super(NetUpsampleNearest3DGrad, self).__init__()
        self.upsample_nearest_3d_grad = G.UpsampleNearest3DGrad()

    def construct(self, grad, input_size, output_size, scales):
        return self.upsample_nearest_3d_grad(grad, input_size, output_size,
                                             scales)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_upsample_nearest_3d_grad_dynamic_shape(mode):
    """
    Feature: Test UpsampleNearest3DGrad op.
    Description: Test the ops in dynamic shape.
    Expectation: Expect correct shape result.
    """
    context.set_context(mode=mode)
    net = NetUpsampleNearest3DGrad()
    input_shape = (2, 2, 2, 2, 2)
    grad_shape = (2, 2, 4, 4, 5)
    x = Tensor(
        np.arange(np.prod(grad_shape)).reshape(grad_shape).astype(np.float32))
    output_size = None
    scales = [2., 2., 2.5]
    x_dyn = Tensor(shape=[None for _ in range(5)], dtype=ms.float32)
    expect = net(x, input_shape, output_size, scales)
    net.set_inputs(x_dyn, input_shape, output_size, scales)
    output = net(x, input_shape, output_size, scales)
    assert expect.asnumpy().shape == output.asnumpy().shape


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_upsample_nearest_3d_dynamic_rank(mode):
    """
    Feature: Test UpsampleNearest3DGrad op.
    Description: Test the ops in dynamic shape.
    Expectation: Expect correct shape result.
    """
    context.set_context(mode=mode)
    net = NetUpsampleNearest3DGrad()
    input_shape = (2, 2, 2, 2, 2)
    grad_shape = (2, 2, 4, 4, 5)
    x = Tensor(
        np.arange(np.prod(grad_shape)).reshape(grad_shape).astype(np.float32))
    output_size = None
    scales = [2., 2., 2.5]
    x_dyn = Tensor(shape=None, dtype=ms.float32)
    expect = net(x, input_shape, output_size, scales)
    net.set_inputs(x_dyn, input_shape, output_size, scales)
    output = net(x, input_shape, output_size, scales)
    assert expect.asnumpy().shape == output.asnumpy().shape


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_upsample_nearest_3d_grad_output_size_fp32(mode):
    """
    Feature: UpsampleNearest3DGrad
    Description: Test cases for UpsampleNearest3DGrad operator with output_size.
    Expectation: The result matches expected output.
    """
    context.set_context(mode=mode)
    input_shape = (2, 2, 2, 2, 2)
    grad_shape = (2, 2, 4, 4, 5)
    grad = Tensor(
        np.arange(np.prod(grad_shape)).reshape(grad_shape).astype(np.float32))
    expect_x = Tensor(
        np.array([[[[[162, 128], [282, 208]], [[642, 448], [762, 528]]],
                   [[[1122, 768], [1242, 848]], [[1602, 1088], [1722, 1168]]]],
                  [[[[2082, 1408], [2202, 1488]], [[2562, 1728], [2682,
                                                                  1808]]],
                   [[[3042, 2048], [3162, 2128]],
                    [[3522, 2368], [3642, 2448]]]]]).astype(np.float32))
    error_x = np.ones(shape=expect_x.shape) * 1.0e-5
    upsample_trilinear_3d_grad = NetUpsampleNearest3DGrad()
    output = upsample_trilinear_3d_grad(grad, input_shape, [4, 4, 5], None)
    diff_x = output.asnumpy() - expect_x
    assert np.all(np.abs(diff_x) < error_x)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_upsample_nearest_3d_grad_scales_fp16(mode):
    """
    Feature: UpsampleNearest3DGrad
    Description: Test cases for UpsampleNearest3DGrad operator with scales.
    Expectation: The result matches expected output.
    """
    context.set_context(mode=mode)
    input_shape = (2, 2, 2, 2, 2)
    grad_shape = (2, 2, 4, 4, 5)
    grad = Tensor(
        np.arange(np.prod(grad_shape)).reshape(grad_shape).astype(np.float16))
    expect_x = Tensor(
        np.array([[[[[162, 128], [282, 208]], [[642, 448], [762, 528]]],
                   [[[1122, 768], [1242, 848]], [[1602, 1088], [1722, 1168]]]],
                  [[[[2082, 1408], [2202, 1488]], [[2562, 1728], [2682,
                                                                  1808]]],
                   [[[3042, 2048], [3162, 2128]],
                    [[3522, 2368], [3642, 2448]]]]]).astype(np.float16))
    error_x = np.ones(shape=expect_x.shape) * 1.0e-3
    upsample_trilinear_3d_grad = NetUpsampleNearest3DGrad()
    output = upsample_trilinear_3d_grad(grad, input_shape, None,
                                        [2.0, 2.0, 2.5])
    diff_x = output.asnumpy() - expect_x
    assert np.all(np.abs(diff_x) < error_x)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_vmap_upsample_nearest3d_grad(mode):
    """
    Feature:  UpsampleNearest3DGrad GPU op vmap feature.
    Description: test the vmap feature of UpsampleNearest3DGrad.
    Expectation: success.
    """
    # 3 batches
    context.set_context(mode=mode)
    input_shape = (1, 1, 2, 2, 2)
    input_tensor = Tensor(
        np.arange(0, 7.2, 0.1).reshape((3, 1, 1, 2, 3, 4)).astype(np.float32))
    net = NetUpsampleNearest3DGrad()
    expect = np.array([[[[[[1.0, 1.8], [1.7, 2.1]], [[5.8, 6.6], [4.1,
                                                                  4.5]]]]],
                       [[[[[10.6, 11.4], [6.5, 6.9]],
                          [[15.4, 16.2], [8.9, 9.299999]]]]],
                       [[[[[20.2, 21.], [11.299999, 11.700001]],
                          [[25.0, 25.8], [13.700001,
                                          14.1]]]]]]).astype(np.float32)
    out_vmap = F.vmap(net,
                      in_axes=(0, None, None, None))(input_tensor, input_shape,
                                                     [2, 3, 4], None)
    error = np.ones(shape=expect.shape) * 1.0e-4
    assert np.all(abs(out_vmap.asnumpy() - expect) < error)
