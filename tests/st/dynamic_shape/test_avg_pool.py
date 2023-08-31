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
import mindspore as ms
<<<<<<< HEAD
<<<<<<< HEAD
from mindspore import nn, ops, mutable


class Net1(nn.Cell):
    def __init__(self, kernel_size=1, strides=1, pad_mode="valid", pad_list=0, ceil_mode=False,
                 count_include_pad=True, divisor_override=0, data_format="NCDHW"):
        super().__init__()
<<<<<<< HEAD
        self.avg_pool = ops.AvgPool(kernel_size, strides, pad_mode, data_format)
=======
from mindspore import nn
from mindspore import ops
from mindspore import context
=======
from mindspore import nn, ops, mutable
>>>>>>> Create Primitive instance with variable arguments


class Net1(nn.Cell):
    def __init__(self, kernel_size=1, strides=1, pad_mode="valid", data_format="NCHW"):
        super().__init__()
<<<<<<< HEAD
        self.avg_pool = ops.AvgPool()
>>>>>>> Add PrimitiveFunction
=======
        self.avg_pool = ops.AvgPool(kernel_size, strides, pad_mode, data_format)
>>>>>>> Create Primitive instance with variable arguments
=======
        self.kernel_size = kernel_size
        self.strides = strides
        self.pad_mode = pad_mode
        self.pad_list = pad_list
        self.ceil_mode = ceil_mode
        self.count_include_pad = count_include_pad
        self.divisor_override = divisor_override
        self.data_format = data_format
        self.avg_pool_3d = ops.AvgPool3D()
>>>>>>> dyn shape:  avg_pool_3d, avg_pool3d_grad

    def construct(self, x):
        return self.avg_pool_3d(x, self.kernel_size, self.strides, self.pad_mode, self.pad_list, self.ceil_mode,
                                self.count_include_pad, self.divisor_override, self.data_format)


<<<<<<< HEAD
<<<<<<< HEAD
=======
>>>>>>> Create Primitive instance with variable arguments
class Net2(nn.Cell):
    def construct(self, x, kernel_size=1, strides=1, pad_mode="valid", data_format="NCHW"):
        op = ops.AvgPool(kernel_size, strides, pad_mode, data_format)
        return op(x)


<<<<<<< HEAD
def test_avg_pool():
    """
    Feature: DynamicShape.
    Description: Test AvgPool with dynamic shape.
    Expectation: No exception.
    """
    ms.set_context(mode=ms.GRAPH_MODE)
    x = ms.Tensor(np.arange(1 * 3 * 3 * 4).reshape(1, 3, 3, 4), ms.float32)
    net = Net1()
    out = net(x)
    print("out:", out)


def test_avg_pool_create_instance_const_args():
    """
    Feature: DynamicShape.
    Description: Create AvgPool instance with constant arguaments.
    Expectation: No exception.
    """
    ms.set_context(mode=ms.GRAPH_MODE)
    x = ms.Tensor(np.arange(1 * 3 * 3 * 4).reshape(1, 3, 3, 4), ms.float32)
    kernel_size = 1
    strides = 1
    pad_mode = "valid"
    data_format = "NCHW"
    net = Net2()
    out = net(x, kernel_size, strides, pad_mode, data_format)
    print("out:", out)


def test_avg_pool_create_instance_var_args():
    """
    Feature: DynamicShape.
    Description: Create AvgPool instance with variable arguaments.
    Expectation: No exception.
    """
    ms.set_context(mode=ms.GRAPH_MODE)
    x = ms.Tensor(np.arange(1 * 3 * 3 * 4).reshape(1, 3, 3, 4), ms.float32)
    kernel_size = mutable(1)
    strides = mutable(1)
    pad_mode = "valid"
    data_format = "NCHW"
    net = Net2()
    out = net(x, kernel_size, strides, pad_mode, data_format)
    print("out:", out)
=======
=======
>>>>>>> Create Primitive instance with variable arguments
def test_avg_pool():
    """
    Feature: DynamicShape.
    Description: Test AvgPool with dynamic shape.
    Expectation: No exception.
    """
    ms.set_context(mode=ms.GRAPH_MODE)
    x = ms.Tensor(np.arange(1 * 3 * 3 * 4).reshape(1, 3, 3, 4), ms.float32)
    net = Net1()
    out = net(x)
    print("out:", out)
<<<<<<< HEAD
>>>>>>> Add PrimitiveFunction
=======


def test_avg_pool_create_instance_const_args():
    """
    Feature: DynamicShape.
    Description: Create AvgPool instance with constant arguaments.
    Expectation: No exception.
    """
    ms.set_context(mode=ms.GRAPH_MODE)
    x = ms.Tensor(np.arange(1 * 3 * 3 * 4).reshape(1, 3, 3, 4), ms.float32)
    kernel_size = 1
    strides = 1
    pad_mode = "valid"
    data_format = "NCHW"
    net = Net2()
    out = net(x, kernel_size, strides, pad_mode, data_format)
    print("out:", out)


def test_avg_pool_create_instance_var_args():
    """
    Feature: DynamicShape.
    Description: Create AvgPool instance with variable arguaments.
    Expectation: No exception.
    """
    ms.set_context(mode=ms.GRAPH_MODE)
    x = ms.Tensor(np.arange(1 * 3 * 3 * 4).reshape(1, 3, 3, 4), ms.float32)
    kernel_size = mutable(1)
    strides = mutable(1)
    pad_mode = "valid"
    data_format = "NCHW"
    net = Net2()
    out = net(x, kernel_size, strides, pad_mode, data_format)
    print("out:", out)
>>>>>>> Create Primitive instance with variable arguments
