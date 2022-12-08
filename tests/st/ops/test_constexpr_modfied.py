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
import mindspore as ms
from mindspore import Tensor, ops, nn
from mindspore import context
context.set_context(mode=context.GRAPH_MODE)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_repeat_interleave():
    """
    Feature: repeat_interleave func
    Description: Verify the result of repeat_interleave
    Expectation: success
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = ops.repeat_interleave

        def construct(self, x):
            return self.func(x, repeats=2, dim=0)

    x = Tensor(np.array([[0, 1, 2], [3, 4, 5]]), ms.int32)
    expect = Tensor(
        np.array([[0, 1, 2], [0, 1, 2], [3, 4, 5], [3, 4, 5]]), ms.int32)
    net = Net()
    output = net(x)
    print(output)
    assert np.allclose(output.asnumpy(), expect.asnumpy())


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_tensor_dot():
    """
    Feature: tensor_dot func
    Description: Verify the result of tensor_dot
    Expectation: success
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = ops.tensor_dot

        def construct(self, input_x1, input_x2):
            return self.func(input_x1, input_x2, ((0, 1), (1, 2)))

    input_x1 = Tensor(np.ones(shape=[1, 2, 3]), ms.float32)
    input_x2 = Tensor(np.ones(shape=[3, 1, 2]), ms.float32)
    expect = Tensor(
        np.array([[2, 2, 2], [2, 2, 2], [2, 2, 2]]), ms.float32)
    net = Net()
    output = net(input_x1, input_x2)
    assert np.allclose(output.asnumpy(), expect.asnumpy())


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_dot():
    """
    Feature: dot func
    Description: Verify the result of dot
    Expectation: success
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = ops.dot

        def construct(self, input_x1, input_x2):
            return self.func(input_x1, input_x2)

    input_x1 = Tensor(np.ones(shape=[1, 2, 3]), ms.float32)
    input_x2 = Tensor(np.ones(shape=[1, 3, 2]), ms.float32)
    expect = Tensor(np.array([[[[3, 3]], [[3, 3]]]]), ms.float32)
    net = Net()
    output = net(input_x1, input_x2)
    assert np.allclose(output.asnumpy(), expect.asnumpy())


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_batch_dot():
    """
    Feature: batch_dot func
    Description: Verify the result of batch_dot
    Expectation: success
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = ops.batch_dot

        def construct(self, input_x1, input_x2):
            return self.func(input_x1, input_x2, (-1, -2))

    input_x1 = Tensor(np.ones(shape=[2, 2, 3]), ms.float32)
    input_x2 = Tensor(np.ones(shape=[2, 3, 2]), ms.float32)
    expect = Tensor(
        np.array([[[3, 3], [3, 3]], [[3, 3], [3, 3]]]), ms.float32)
    net = Net()
    output = net(input_x1, input_x2)
    assert np.allclose(output.asnumpy(), expect.asnumpy())


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_cummin():
    """
    Feature: cummin func
    Description: Verify the result of cummin
    Expectation: success
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = ops.cummin

        def construct(self, a):
            return self.func(a, 0)

    a = Tensor([-0.2284, -0.6628, 0.0975, 0.2680, -1.3298, -0.4220], ms.float32)
    expect = Tensor(np.array(
        [-0.2284, -0.6628, -0.6628, -0.6628, -1.3298, -1.3298]), ms.float32)
    net = Net()
    output = net(a)
    assert np.allclose(output[0].asnumpy(), expect.asnumpy())


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_matmul():
    """
    Feature: matmul func
    Description: Verify the result of matmul
    Expectation: success
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = ops.matmul

        def construct(self, a, b):
            return self.func(a, b)

    x1 = Tensor(np.arange(1*3).reshape(1, 3), ms.float32)
    x2 = Tensor(np.arange(3*2).reshape(3, 2), ms.float32)
    expect = Tensor(np.array([10, 13]), ms.float32)
    net = Net()
    output = net(x1, x2)
    assert np.allclose(output.asnumpy(), expect.asnumpy())


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_flip():
    """
    Feature: flip func
    Description: Verify the result of flip
    Expectation: success
    """
    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = ops.flip

        def construct(self, a):
            return self.func(a, (0, 2))

    x = Tensor(np.arange(8).reshape((2, 2, 2)))
    expect = Tensor(
        np.array([[[5, 4], [7, 6]], [[1, 0], [3, 2]]]), ms.int32)
    net = Net()
    output = net(x)
    assert np.allclose(output.asnumpy(), expect.asnumpy())


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_calculate_expert_capacity():
    """
    Feature: calculate_expert_capacity func
    Description: Verify the result of calculate_expert_capacity
    Expectation: success
    """
    from mindspore.nn.transformer.moe import calculate_expert_capacity

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = calculate_expert_capacity

        def construct(self, k, tokens_per_group, capacity_factor, expert_dim):
            return self.func(k, tokens_per_group, capacity_factor, expert_dim)
    net = Net()
    assert net(10.1, 2.0, 3.3, 4) == 17


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_infer_out_shape():
    """
    Feature: _infer_out_shape func
    Description: Verify the result of _infer_out_shape
    Expectation: success
    """
    from mindspore.numpy.utils_const import _infer_out_shape

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = _infer_out_shape

        def construct(self, *shape):
            return self.func(*shape)
    net = Net()
    assert net((5,), (6, 1), (7, 1, 5), (8, 1, 6, 1)) == (8, 7, 6, 5)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_canonicalize_axis():
    """
    Feature: _canonicalize_axis func
    Description: Verify the result of _canonicalize_axis
    Expectation: success
    """
    from mindspore.numpy.utils_const import _canonicalize_axis

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = _canonicalize_axis

        def construct(self, axis, ndim):
            return self.func(axis, ndim)
    net = Net()
    assert net(0, 2) == 0


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_generate_inverse_index():
    """
    Feature: ms_len_with_iterable_check func
    Description: Verify the result of ms_len_with_iterable_check
    Expectation: success
    """
    from mindspore.ops._grad.grad_array_ops import _generate_inverse_index

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = _generate_inverse_index

        def construct(self, x_shape, axis):
            return self.func(x_shape, axis)
    x_shape = (3, 2, 3)
    axis = 2
    net = Net()
    assert net(x_shape, axis) == (1, 2, 0)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_split_shape_index():
    """
    Feature: ms_len_with_iterable_check func
    Description: Verify the result of ms_len_with_iterable_check
    Expectation: success
    """
    from mindspore.ops._grad.grad_math_ops import _split_shape_index

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = _split_shape_index

        def construct(self, input_shape, axis):
            return self.func(input_shape, axis)
    input_shape = (2, 3, 4, 4)
    axis = 3
    net = Net()
    out1, out2 = net(input_shape, axis)
    assert  out1 == (4, 24)
    assert  out2 == (3, 0, 1, 2)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_bias_add_gradgrad_helper():
    """
    Feature: ms_len_with_iterable_check func
    Description: Verify the result of ms_len_with_iterable_check
    Expectation: success
    """
    from mindspore.ops._grad.grad_nn_ops import bias_add_gradgrad_helper

    class Net(nn.Cell):
        def __init__(self, data_format):
            super(Net, self).__init__()
            self.func = bias_add_gradgrad_helper
            self.data_format = data_format

        def construct(self, shape, bias_shape):
            return self.func(shape, bias_shape, self.data_format)
    shape = (2, 3, 4, 4)
    bias_shape = (1, 3)
    data_format = "NCHW"
    net = Net(data_format)
    out1, out2 = net(shape, bias_shape)
    assert out1 == (1, 1, 3, 1, 1)
    assert out2 == (2, 1, 4, 4)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_fft_rank_offset():
    """
    Feature: ms_len_with_iterable_check func
    Description: Verify the result of ms_len_with_iterable_check
    Expectation: success
    """
    from mindspore.ops._grad_experimental.grad_math_ops import _fft_rank_offset

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = _fft_rank_offset

        def construct(self, norm_shape, rank):
            return self.func(norm_shape, rank)
    norm_shape = (1, 2, 3, 4, 5, 10)
    rank = 3
    net = Net()
    assert net(norm_shape, rank) == 200


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_rfft_reshape():
    """
    Feature: ms_len_with_iterable_check func
    Description: Verify the result of ms_len_with_iterable_check
    Expectation: success
    """
    from mindspore.ops._grad_experimental.grad_math_ops import _rfft_reshape

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = _rfft_reshape

        def construct(self, shape_a, shape_b):
            return self.func(shape_a, shape_b)
    shape_a = (1, 2, 3, 4, 5)
    shape_b = (2, 5, 7, 8)
    net = Net()
    assert net(shape_a, shape_b) == (1, 1, 1, 2, 5, 7, 8)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_rfft_tile_reshape():
    """
    Feature: ms_len_with_iterable_check func
    Description: Verify the result of ms_len_with_iterable_check
    Expectation: success
    """
    from mindspore.ops._grad_experimental.grad_math_ops import _rfft_tile_reshape

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = _rfft_tile_reshape

        def construct(self, shape_a):
            return self.func(shape_a)
    shape_a = (1, 2, 3, 4, 5)
    net = Net()
    assert net(shape_a) == (1, 2, 3, 1, 1)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_rfft_last_term_shape():
    """
    Feature: ms_len_with_iterable_check func
    Description: Verify the result of ms_len_with_iterable_check
    Expectation: success
    """
    from mindspore.ops._grad_experimental.grad_math_ops import _rfft_last_term_shape

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = _rfft_last_term_shape

        def construct(self, shape_a, shape_b):
            return self.func(shape_a, shape_b)
    shape_a = (1, 2, 3, 4, 5)
    shape_b = (2, 5, 7, 8)
    net = Net()
    assert net(shape_a, shape_b) == (1, 1, 1, 1, 2, 5, 7, 8)
