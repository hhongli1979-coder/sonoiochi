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
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, nn, mutable


class TraceNet(nn.Cell):
    def __init__(self, dtype=None):
        super(TraceNet, self).__init__()
        self.dtype = dtype

    def construct(self, a, offset, axis1, axis2):
        return a.trace(offset, axis1, axis2, self.dtype)


class TraceGradNet(nn.Cell):
    def __init__(self, net):
        super(TraceGradNet, self).__init__()
        self.net = net
        self.grad = ops.GradOperation(sens_param=True)

    def construct(self, a, offset, axis1, axis2, dout):
        gout = self.grad(self.net)(a, offset, axis1, axis2, dout)
        return gout


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)


def generate_expect_forward_output(a, offset=0, axis1=0, axis2=1, dtype=None):
    return np.trace(a, offset, axis1, axis2, dtype)


def generate_expect_backward_output(a, offset=0, axis1=0, axis2=1, dout=None):
    da = np.zeros_like(a)
    perm = []
    for i in range(a.ndim):
        if (i != axis1 and i != axis2):
            perm.append(i)
    perm.append(axis1)
    perm.append(axis2)
    da = da.transpose(perm)
    min_size = min(da.shape[-1], da.shape[-2])
    row_st = 0
    col_st = 0
    diag_count = 0
    if offset < 0:
        row_st = -offset
        col_st = 0
        diag_count = min_size + offset
    else:
        row_st = 0
        col_st = offset
        diag_count = min_size - offset
    for i in range(diag_count):
        da[..., row_st + i, col_st + i] = dout
    rev_perm = np.arange(a.ndim)
    for i in range(a.ndim):
        rev_perm[perm[i]] = i
    da = da.transpose(rev_perm)
    return da


def trace_forward_func(a, offset=0, axis1=0, axis2=1, dtype=None):
    net = TraceNet(dtype)
    return net(a, offset, axis1, axis2)


def trace_backward_func(a, offset=0, axis1=0, axis2=1, dout=None):
    net = TraceNet()
    grad_net = TraceGradNet(net)
    return grad_net(a, offset, axis1, axis2, dout)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_trace_forward(mode):
    """
    Feature: numpy.trace
    Description: test function trace forward.
    Expectation: success
    """
    ms.context.set_context(mode=mode)
    in_np = generate_random_input((5, 5, 5), np.float32)
    output = trace_forward_func(ms.Tensor(in_np))
    expect = generate_expect_forward_output(in_np)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3, atol=1e-5)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_trace_backward(mode):
    """
    Feature: numpy.trace
    Description: test function trace backward.
    Expectation: success
    """
    ms.context.set_context(mode=mode)
    in_np = generate_random_input((5, 5, 5), np.float32)
    dout = generate_random_input((5,), np.float32)
    net = TraceNet()
    grad_net = TraceGradNet(net)
    grad_net.set_train()
    grad = grad_net(ms.Tensor(in_np), offset=0, axis1=0,
                    axis2=1, dout=ms.Tensor(dout))
    expect = generate_expect_backward_output(
        in_np, offset=0, axis1=0, axis2=1, dout=dout)
    np.testing.assert_allclose(
        grad.asnumpy(), expect, rtol=1e-3, atol=1e-5)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_trace_forward_dynamic_shape(mode):
    """
    Feature: numpy.trace
    Description: test function trace forward with dynamic shape.
    Expectation: success
    """
    ms.context.set_context(mode=mode)

    in_dyn = ms.Tensor(shape=[None, None, None], dtype=ms.float32)
    offset_dyn = mutable(0)
    axis1_dyn = mutable(0)
    axis2_dyn = mutable(1)
    net = TraceNet()
    net.set_inputs(in_dyn, offset_dyn, axis1_dyn, axis2_dyn)

    offset = 0
    axis1 = 0
    axis2 = 1

    in1 = generate_random_input((6, 6, 6), np.float32)
    output = net(ms.Tensor(in1), offset, axis1, axis2)
    expect = generate_expect_forward_output(in1, offset, axis1, axis2)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3, atol=1e-5)

    in1 = generate_random_input((5, 5, 5), np.float32)
    output = net(ms.Tensor(in1), offset, axis1, axis2)
    expect = generate_expect_forward_output(in1, offset, axis1, axis2)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3, atol=1e-5)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_trace_forward_dynamic_rank(mode):
    """
    Feature: numpy.trace
    Description: test function trace forward with dynamic rank.
    Expectation: success
    """
    ms.context.set_context(mode=mode)

    in_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    offset_dyn = mutable(0)
    axis1_dyn = mutable(0)
    axis2_dyn = mutable(1)
    net = TraceNet()
    net.set_inputs(in_dyn, offset_dyn, axis1_dyn, axis2_dyn)

    offset = 0
    axis1 = 0
    axis2 = 1

    in1 = generate_random_input((6, 6, 6), np.float32)
    output = net(ms.Tensor(in1), offset, axis1, axis2)
    expect = generate_expect_forward_output(in1, offset, axis1, axis2)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3, atol=1e-5)

    in2 = generate_random_input((5, 5, 5), np.float32)
    output = net(ms.Tensor(in2), offset, axis1, axis2)
    expect = generate_expect_forward_output(in2, offset, axis1, axis2)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3, atol=1e-5)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
def test_ops_trace_backward_dynamic_shape(mode):
    """
    Feature: numpy.trace
    Description: test function trace backward with dynamic shape.
    Expectation: success
    """
    ms.context.set_context(mode=mode)

    in_dyn = ms.Tensor(shape=[None, None, None], dtype=ms.float32)
    offset_dyn = mutable(0)
    axis1_dyn = mutable(0)
    axis2_dyn = mutable(1)
    net = TraceNet()
    grad_net = TraceGradNet(net)
    grad_net.set_train()

    offset = 0
    axis1 = 0
    axis2 = 1

    in1 = generate_random_input((6, 6, 6), np.float32)
    dout1 = generate_random_input((6,), np.float32)
    grad_net.set_inputs(in_dyn, offset_dyn, axis1_dyn,
                        axis2_dyn, ms.Tensor(dout1))
    grad = grad_net(ms.Tensor(in1), offset, axis1,
                    axis2, dout=ms.Tensor(dout1))
    expect = generate_expect_backward_output(
        in1, offset, axis1, axis2, dout=dout1)
    np.testing.assert_allclose(
        grad.asnumpy(), expect, rtol=1e-3, atol=1e-5)

    in2 = generate_random_input((5, 5, 5), np.float32)
    dout2 = generate_random_input((5,), np.float32)
    grad_net.set_inputs(in_dyn, offset_dyn, axis1_dyn,
                        axis2_dyn, ms.Tensor(dout2))
    grad = grad_net(ms.Tensor(in2), offset, axis1,
                    axis2, dout=ms.Tensor(dout2))
    expect = generate_expect_backward_output(
        in2, offset, axis1, axis2, dout=dout2)
    np.testing.assert_allclose(
        grad.asnumpy(), expect, rtol=1e-3, atol=1e-5)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_ops_trace_backward_dynamic_rank(mode):
    """
    Feature: numpy.trace
    Description: test function trace backward with dynamic rank.
    Expectation: success
    """
    ms.context.set_context(mode=mode)

    in_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    offset_dyn = mutable(0)
    axis1_dyn = mutable(0)
    axis2_dyn = mutable(1)
    net = TraceNet()
    grad_net = TraceGradNet(net)
    grad_net.set_train()

    offset = 0
    axis1 = 0
    axis2 = 1

    in1 = generate_random_input((6, 6, 6), np.float32)
    dout1 = generate_random_input((6,), np.float32)
    grad_net.set_inputs(in_dyn, offset_dyn, axis1_dyn,
                        axis2_dyn, ms.Tensor(dout1))
    grad = grad_net(ms.Tensor(in1), offset, axis1,
                    axis2, dout=ms.Tensor(dout1))
    expect = generate_expect_backward_output(
        in1, offset, axis1, axis2, dout=dout1)
    np.testing.assert_allclose(
        grad.asnumpy(), expect, rtol=1e-3, atol=1e-5)

    in2 = generate_random_input((5, 5, 5), np.float32)
    dout2 = generate_random_input((5,), np.float32)
    grad_net.set_inputs(in_dyn, offset_dyn, axis1_dyn,
                        axis2_dyn, ms.Tensor(dout2))
    grad = grad_net(ms.Tensor(in2), offset, axis1,
                    axis2, dout=ms.Tensor(dout2))
    expect = generate_expect_backward_output(
        in2, offset, axis1, axis2, dout=dout2)
    np.testing.assert_allclose(
        grad.asnumpy(), expect, rtol=1e-3, atol=1e-5)
