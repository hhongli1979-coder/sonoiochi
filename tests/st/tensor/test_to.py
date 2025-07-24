# Copyright 2025 Huawei Technologies Co., Ltd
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
from tests.mark_utils import arg_mark
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor, value_and_grad
from mindspore.ops.auto_generate.gen_ops_prim import to_device_op, to_dtype_op

def test_to_device():
    """
    Feature: to_device_op
    Description: Test to_device_op
    Expectation: success
    """

    x = Tensor(1.0, ms.float32)
    out = to_device_op(x, "Ascend")
    assert "Ascend" in out.device
    assert "CPU" in x.device

    out = to_device_op(out, "CPU")
    assert "CPU" in out.device

    out = to_device_op(x, "CPU")
    assert "CPU" in out.device

    out = to_device_op(x, "Ascend", ms.float16)
    assert "Ascend" in out.device
    assert out.dtype == ms.float16

    out = to_device_op(x, "Ascend", ms.float16, non_blocking=True)
    assert "Ascend" in out.device
    assert out.dtype == ms.float16

    x = Tensor(1.0, ms.float32)
    out = to_device_op(x, "CPU", ms.float32, non_blocking=True, copy=True)
    assert "CPU" in out.device
    assert out.dtype == ms.float32
    assert out.data_ptr() != x.data_ptr()

    out = to_device_op(x, "CPU", ms.float32, non_blocking=True, copy=False)
    assert "CPU" in out.device
    assert out.dtype == ms.float32
    assert out.data_ptr() == x.data_ptr()

def test_tensor_api_to_device():
    """
    Feature: tensor.to(device)
    Description: Test tensor.to(device) overload
    Expectation: success
    """

    x = Tensor(1.0, ms.float32)
    out = x.to("Ascend")
    assert "Ascend" in out.device
    assert "CPU" in x.device

    out = out.to("CPU")
    assert "CPU" in out.device

    out = x.to("CPU")
    assert "CPU" in out.device

    out = x.to("Ascend", ms.float16)
    assert "Ascend" in out.device
    assert out.dtype == ms.float16

    out = x.to("Ascend", ms.float16, non_blocking=True)
    assert "Ascend" in out.device
    assert out.dtype == ms.float16

    x = Tensor(1.0, ms.float32)
    out = x.to("CPU", ms.float32, non_blocking=True, copy=True)
    assert "CPU" in out.device
    assert out.dtype == ms.float32
    assert out.data_ptr() != x.data_ptr()

    out = x.to("CPU", ms.float32, non_blocking=True, copy=False)
    assert "CPU" in out.device
    assert out.dtype == ms.float32
    assert out.data_ptr() == x.data_ptr()


def test_to_device_grad():
    """
    Feature: to_device_op
    Description: Test to_device_op grad
    Expectation: success
    """

    class Net(nn.Cell):
        def construct(self, x, y, z):
            w = to_device_op(x, "Ascend")
            return w * y * z

    x = Tensor([1, 2], ms.float32)
    y = Tensor([-2, 3], ms.float32)
    z = Tensor([0, 3], ms.float32)

    net = Net()
    grad_fn = value_and_grad(net, grad_position=0)
    output, inputs_grad = grad_fn(x, y, z)
    assert (output.asnumpy() == [-0.0, 18.0]).all()
    assert (inputs_grad.asnumpy() == [-0.0, 9.0]).all()


def test_tensor_api_to_device_grad():
    """
    Feature: Tensor.to(device)
    Description: Test Tensor.to(device) grad
    Expectation: success
    """

    class Net(nn.Cell):
        def construct(self, x, y, z):
            w = x.to("Ascend")
            return w * y * z

    x = Tensor([1, 2], ms.float32)
    y = Tensor([-2, 3], ms.float32)
    z = Tensor([0, 3], ms.float32)

    net = Net()
    grad_fn = value_and_grad(net, grad_position=0)
    output, inputs_grad = grad_fn(x, y, z)
    assert (output.asnumpy() == [-0.0, 18.0]).all()
    assert (inputs_grad.asnumpy() == [-0.0, 9.0]).all()


def test_to_dtype():
    """
    Feature: Tensor.to(dtype)
    Description: Test Tensor.to(dtype) grad
    Expectation: success
    """

    x = Tensor(1.0, ms.float32)

    assert to_dtype_op(x, ms.float64).dtype == ms.float64
    assert to_dtype_op(x, ms.float16).dtype == ms.float16
    assert to_dtype_op(x, ms.int32).dtype == ms.int32
    assert to_dtype_op(x, ms.int64).dtype == ms.int64


def test_tensor_api_to_dtype():
    """
    Feature: Tensor.to(dtype)
    Description: Test Tensor.to(dtype) grad
    Expectation: success
    """

    x = Tensor(1.0, ms.float32)

    assert x.to(ms.float64).dtype == ms.float64
    assert x.to(ms.float16).dtype == ms.float16
    assert x.to(ms.int32).dtype == ms.int32
    assert x.to(ms.int64).dtype == ms.int64


def test_to_dtype_grad():
    """
    Feature: Tensor.to(dtype)
    Description: Test Tensor.to(dtype) grad
    Expectation: success
    """
    class Net(nn.Cell):
        def construct(self, x, y, z):
            w = to_dtype_op(x, ms.float16)
            return w * y * z

    net = Net()
    grad_fn = value_and_grad(net, grad_position=0)

    x = Tensor([1, 2], ms.float32)
    y = Tensor([-2, 3], ms.float32)
    z = Tensor([0, 3], ms.float32)
    output, inputs_grad = grad_fn(x, y, z)
    assert (output.asnumpy() == [-0.0, 18.0]).all()
    assert (inputs_grad.asnumpy() == [-0.0, 9.0]).all()


def test_tensor_api_to_dtype_grad():
    """
    Feature: Tensor.to(dtype)
    Description: Test Tensor.to(dtype) grad
    Expectation: success
    """
    class Net(nn.Cell):
        def construct(self, x, y, z):
            w = x.to(ms.float16)
            return w * y * z

    net = Net()
    grad_fn = value_and_grad(net, grad_position=0)

    x = Tensor([1, 2], ms.float32)
    y = Tensor([-2, 3], ms.float32)
    z = Tensor([0, 3], ms.float32)
    output, inputs_grad = grad_fn(x, y, z)
    assert (output.asnumpy() == [-0.0, 18.0]).all()
    assert (inputs_grad.asnumpy() == [-0.0, 9.0]).all()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='unessential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
def test_tensor_to(mode):
    """
    Feature: tensor.to
    Description: Test tensor.to overload
    Expectation: success
    """
    ms.set_context(mode=mode)
    test_to_device()
    test_to_device_grad()

    test_to_dtype()
    test_to_dtype_grad()

    test_tensor_api_to_device()
    test_tensor_api_to_device_grad()
    test_tensor_api_to_dtype()
    test_tensor_api_to_dtype_grad()
