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


class NetUpsampleTrilinear3DGrad(nn.Cell):

    def __init__(self, align_corners=False):
        super(NetUpsampleTrilinear3DGrad, self).__init__()
        self.upsample_trilinear_3d_grad = G.UpsampleTrilinear3DGrad(
            align_corners=align_corners)

    def construct(self, grad, input_size, output_size, scales):
        return self.upsample_trilinear_3d_grad(grad, input_size, output_size,
                                               scales)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_upsample_trilinear_3d_grad_dynamic_shape(mode):
    """
    Feature: Test NetUpsampleTrilinear3DGrad op.
    Description: Test the ops in dynamic shape.
    Expectation: Expect correct shape result.
    """
    context.set_context(mode=mode)
    net = NetUpsampleTrilinear3DGrad()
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
def test_upsample_trilinear_3d_dynamic_rank(mode):
    """
    Feature: Test NetUpsampleTrilinear3DGrad op.
    Description: Test the ops in dynamic shape.
    Expectation: Expect correct shape result.
    """
    context.set_context(mode=mode)
    net = NetUpsampleTrilinear3DGrad()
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
def test_upsample_trilinear_3d_grad_output_size(mode):
    """
    Feature: UpsampleTrilinear3DGrad
    Description: Test cases for UpsampleTrilinear3DGrad operator with output_size.
    Expectation: The result matches expected output.
    """
    context.set_context(mode=mode)
    input_shape = (1, 1, 2, 2, 2)
    grad = Tensor(
        np.arange(0, 1.8, 0.1).reshape((1, 1, 2, 3, 3)).astype(np.float32))
    expect = np.array([[[[[0.3, 0.6], [1.2, 1.5]],
                          [[2.325, 2.6250002], [3.2250001, 3.5250003]]]]]).astype(np.float32)
    error = np.ones(shape=expect.shape) * 1.0e-4
    upsample_trilinear_3d_grad = NetUpsampleTrilinear3DGrad(
        align_corners=False)
    output = upsample_trilinear_3d_grad(grad, input_shape, [2, 3, 3], None)
    diff = abs(output.asnumpy() - expect)
    assert np.all(diff < error)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_upsample_trilinear_3d_grad_output_size_align_corners(mode):
    """
    Feature: UpsampleTrilinear3DGrad
    Description: Test cases for UpsampleTrilinear3DGrad operator with output_size.
    Expectation: The result matches expected output.
    """
    context.set_context(mode=mode)
    input_shape = (1, 1, 2, 2, 2)
    grad = Tensor(
        np.arange(0, 1.8, 0.1).reshape((1, 1, 2, 3, 3)).astype(np.float32))
    expect = np.array([[[[[0.3, 0.6], [1.2, 1.5]],
                          [[2.325, 2.6250002], [3.2250001, 3.5250003]]]]]).astype(np.float32)
    error = np.ones(shape=expect.shape) * 1.0e-4
    upsample_trilinear_3d_grad = NetUpsampleTrilinear3DGrad(
        align_corners=True)
    output = upsample_trilinear_3d_grad(grad, input_shape, [2, 3, 3], None)
    diff = abs(output.asnumpy() - expect)
    assert np.all(diff < error)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_upsample_trilinear_3d_grad_scales_align_corners(mode):
    """
    Feature: UpsampleTrilinear3DGrad
    Description: Test cases for UpsampleTrilinear3DGrad operator with scales.
    Expectation: The result matches expected output.
    """
    context.set_context(mode=mode)
    input_shape = (1, 1, 2, 2, 2)
    grad = Tensor(
        np.arange(0, 1.8, 0.1).reshape((1, 1, 2, 3, 3)).astype(np.float32))
    expect = np.array([[[[[0.3, 0.6], [1.2, 1.5]],
                          [[2.325, 2.6250002], [3.2250001, 3.5250003]]]]]).astype(np.float32)
    error = np.ones(shape=expect.shape) * 1.0e-4
    upsample_trilinear_3d_grad = NetUpsampleTrilinear3DGrad(align_corners=True)
    output = upsample_trilinear_3d_grad(grad, input_shape, None,
                                        [1.0, 1.5, 1.5])
    diff = abs(output.asnumpy() - expect)
    assert np.all(diff < error)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_upsample_trilinear_3d_grad_scales(mode):
    """
    Feature: UpsampleTrilinear3DGrad
    Description: Test cases for UpsampleTrilinear3DGrad operator with scales.
    Expectation: The result matches expected output.
    """
    context.set_context(mode=mode)
    input_shape = (1, 1, 2, 2, 2)
    grad = Tensor(
        np.arange(0, 1.8, 0.1).reshape((1, 1, 2, 3, 3)).astype(np.float32))
    expect = np.array([[[[[0.3, 0.6], [1.2, 1.5]],
                          [[2.325, 2.6250002], [3.2250001, 3.5250003]]]]]).astype(np.float32)
    error = np.ones(shape=expect.shape) * 1.0e-4
    upsample_trilinear_3d_grad = NetUpsampleTrilinear3DGrad()
    output = upsample_trilinear_3d_grad(grad, input_shape, None,
                                        [1.0, 1.5, 1.5])
    diff = abs(output.asnumpy() - expect)
    assert np.all(diff < error)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_vmap_upsample_trilinear_3d_grad(mode):
    """
    Feature:  UpsampleTrilinear3DGrad GPU op vmap feature.
    Description: test the vmap feature of UpsampleTrilinear3DGrad.
    Expectation: success.
    """
    context.set_context(mode=mode)
    # 3 batches
    input_shape = (1, 1, 2, 2, 2)
    input_tensor = Tensor(
        np.arange(0, 5.4, 0.1).reshape((3, 1, 1, 2, 3, 3)).astype(np.float32))
    net = NetUpsampleTrilinear3DGrad(align_corners=False)
    expect = np.array([[[[[[0.3, 0.6], [1.2, 1.5]],
                          [[2.325, 2.6250002], [3.2250001, 3.5250003]]]]],
                       [[[[[4.35, 4.65], [5.25, 5.5499997]],
                          [[6.375, 6.675], [7.275, 7.575]]]]],
                       [[[[[8.4, 8.700001], [9.299999, 9.599999]],
                          [[10.425001, 10.725],
                           [11.325, 11.625001]]]]]]).astype(np.float32)
    out_vmap = F.vmap(net,
                      in_axes=(0, None, None, None))(input_tensor, input_shape,
                                                     [2, 3, 3], None)
    error = np.ones(shape=expect.shape) * 1.0e-4
    assert np.all(abs(out_vmap.asnumpy() - expect) < error)
