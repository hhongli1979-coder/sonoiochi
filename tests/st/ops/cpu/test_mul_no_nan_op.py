# Copyright 2020 Huawei Technologies Co., Ltd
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

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P
import tensorflow as tf
from mindspore.ops.composite import GradOperation
import pytest


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.mul_no_nan = P.MulNoNan()

    def construct(self, x_, y_):
        return self.mul_no_nan(x_, y_)


class Grad(nn.Cell):
    def __init__(self, network):
        super(Grad, self).__init__()
        self.grad = GradOperation(get_all=True, sens_param=False)
        self.network = network

    def construct(self, x, y):
        gout = self.grad(self.network)(x, y)
        return gout


def test_input_0D():
    x = 1.0
    y = 2.0
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))


def test_input_1D():
    x = np.random.randn(2).astype(np.float16)
    y = np.random.randn(2).astype(np.float16)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))


def test_input_2D():
    x = np.random.randn(2,3).astype(np.float16)
    y = np.random.randn(2,3).astype(np.float16)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))


def test_input_3D():
    x = np.random.randn(2,3,4).astype(np.float16)
    y = np.random.randn(2,3,4).astype(np.float16)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))  


def test_input_4D():
    x = np.random.randn(2,3,4,5).astype(np.float16)
    y = np.random.randn(2,3,4,5).astype(np.float16)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))  


def test_input_5D():
    x = np.random.randn(2,3,4,5,6).astype(np.float16)
    y = np.random.randn(2,3,4,5,6).astype(np.float16)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))


def test_input_6D():
    x = np.random.randn(2,3,4,5,6,7).astype(np.float16)
    y = np.random.randn(2,3,4,5,6,7).astype(np.float16)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))


def test_input_7D():
    x = np.random.randn(2,3,4,5,6,7,8).astype(np.float16)
    y = np.random.randn(2,3,4,5,6,7,8).astype(np.float16)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))


def test_net_uint8():
    x = np.array([[1, 2, 3],[4, 5, 6]]).astype(np.uint8)
    y = np.array([[9, 8, 7],[6, 5, 4]]).astype(np.uint8)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = np.array([[9, 16, 21],[24, 25, 24]]).astype(np.uint8)
    assert np.all(output.asnumpy() == tout)

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    assert np.all(output.asnumpy() == tout)


def test_net_uint16():
    x = np.array([[1, 2, 3],[4, 5, 6]]).astype(np.uint16)
    y = np.array([[9, 8, 7],[6, 5, 4]]).astype(np.uint16)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = np.array([[9, 16, 21],[24, 25, 24]]).astype(np.uint16)
    assert np.all(output.asnumpy() == tout)

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    assert np.all(output.asnumpy() == tout)


def test_net_uint32():
    x = np.array([[1, 2, 3],[4, 5, 6]]).astype(np.uint32)
    y = np.array([[9, 8, 7],[6, 5, 4]]).astype(np.uint32)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = np.array([[9, 16, 21],[24, 25, 24]]).astype(np.uint32)
    assert np.all(output.asnumpy() == tout)

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    assert np.all(output.asnumpy() == tout)


def test_net_uint64():
    x = np.array([[1, 2, 3],[4, 5, 6]]).astype(np.uint64)
    y = np.array([[9, 8, 7],[6, 5, 4]]).astype(np.uint64)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = np.array([[9, 16, 21],[24, 25, 24]]).astype(np.uint64)
    assert np.all(output.asnumpy() == tout)

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    assert np.all(output.asnumpy() == tout)


def test_net_int8():
    x = np.array([[1, -2, 3],[4, -5, 6]]).astype(np.int8)
    y = np.array([[9, 8, 7],[6, 5, 4]]).astype(np.int8)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = np.array([[9, -16, 21],[24, -25, 24]]).astype(np.int8)
    assert np.all(output.asnumpy() == tout)

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    assert np.all(output.asnumpy() == tout)


def test_net_int16():
    x = np.array([[1, -2, 3],[4, -5, 6]]).astype(np.int16)
    y = np.array([[9, 8, 7],[6, 5, 4]]).astype(np.int16)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = np.array([[9, -16, 21],[24, -25, 24]]).astype(np.int16)
    assert np.all(output.asnumpy() == tout)

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    assert np.all(output.asnumpy() == tout)


def test_net_int32():
    x = np.array([[1, -2, 3],[4, -5, 6]]).astype(np.int32)
    y = np.array([[9, 8, 7],[6, 5, 4]]).astype(np.int32)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = np.array([[9, -16, 21],[24, -25, 24]]).astype(np.int32)
    assert np.all(output.asnumpy() == tout)

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    assert np.all(output.asnumpy() == tout)


def test_net_int64():
    x = np.array([[1, -2, 3],[4, -5, 6]]).astype(np.int64)
    y = np.array([[9, 8, 7],[6, 5, 4]]).astype(np.int64)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = np.array([[9, -16, 21],[24, -25, 24]]).astype(np.int64)
    assert np.all(output.asnumpy() == tout)

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    assert np.all(output.asnumpy() == tout)


def test_net_float16():
    x = np.random.randn(1, 3, 3, 4).astype(np.float16)
    y = np.random.randn(1, 3, 3, 4).astype(np.float16)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))

def test_net_float32():
    x = np.random.randn(1, 3, 3, 4).astype(np.float32)
    y = np.random.randn(1, 3, 3, 4).astype(np.float32)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))


def test_net_float64():
    x = np.random.randn(1, 3, 3, 4).astype(np.float64)
    y = np.random.randn(1, 3, 3, 4).astype(np.float64)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))


def test_net_bcast():
    x = np.random.randn(1, 3, 3, 4).astype(np.float32)
    y = np.random.randn(1, 1, 3, 4).astype(np.float32)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    assert np.all(output.asnumpy() == tf.compat.v1.Session().run(tout))    

def test_net_nan():
    x = np.array([[-1, 6.0, 0],[0, np.nan, 4.0]]).astype(np.float32)
    y = np.array([[-1, 4.0, np.nan],[np.nan, 0, 1.0]]).astype(np.float32)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    tout = tf.compat.v1.raw_ops.MulNoNan(x=x, y=y)
    assert np.all((output.asnumpy() == tf.compat.v1.Session().run(tout)) | (np.isnan(output.asnumpy()) & np.isnan(tf.compat.v1.Session().run(tout))))


    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    output = mul_no_nan(Tensor(x), Tensor(y))
    assert np.all((output.asnumpy() == tf.compat.v1.Session().run(tout)) | (np.isnan(output.asnumpy()) & np.isnan(tf.compat.v1.Session().run(tout))))



def test_grad():
    x = np.random.randn(1, 3, 3, 4).astype(np.float32)
    w = np.random.randn(1, 3, 3, 4).astype(np.float32)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    grad_net = Grad(Net())                  
    grad_output = grad_net(Tensor(x), Tensor(w))                  
    a = tf.constant(value=x, dtype=tf.float32)
    b = tf.constant(value=w, dtype=tf.float32)
    z = tf.compat.v1.raw_ops.MulNoNan(x=a, y=b)
    g = tf.gradients(z, [a, b])
    assert np.all((grad_output[0].asnumpy() == tf.compat.v1.Session().run(g[0])) | (np.isnan(grad_output[0].asnumpy()) & np.isnan(tf.compat.v1.Session().run(g[0]))))
    assert np.all((grad_output[1].asnumpy() == tf.compat.v1.Session().run(g[1])) | (np.isnan(grad_output[1].asnumpy()) & np.isnan(tf.compat.v1.Session().run(g[1]))))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    grad_net = Grad(Net())                  
    grad_output = grad_net(Tensor(x), Tensor(w))                 
    a = tf.constant(value=x, dtype=tf.float32)
    b = tf.constant(value=w, dtype=tf.float32)
    z = tf.compat.v1.raw_ops.MulNoNan(x=a, y=b)
    g = tf.gradients(z, [a, b])
    assert np.all((grad_output[0].asnumpy() == tf.compat.v1.Session().run(g[0])) | (np.isnan(grad_output[0].asnumpy()) & np.isnan(tf.compat.v1.Session().run(g[0]))))
    assert np.all((grad_output[1].asnumpy() == tf.compat.v1.Session().run(g[1])) | (np.isnan(grad_output[1].asnumpy()) & np.isnan(tf.compat.v1.Session().run(g[1]))))


def test_grad_nan():
    x = np.array([[-1, 6.0, 0],[0, np.nan, 4.0]]).astype(np.float32)
    w = np.array([[-1, 4.0, np.nan],[np.nan, 0, 1.0]]).astype(np.float32)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    grad_net = Grad(Net())                  
    grad_output = grad_net(Tensor(x), Tensor(w))                  
    a = tf.constant(value=x, dtype=tf.float32)
    b = tf.constant(value=w, dtype=tf.float32)
    z = tf.compat.v1.raw_ops.MulNoNan(x=a, y=b)
    g = tf.gradients(z, [a, b])
    assert np.all((grad_output[0].asnumpy() == tf.compat.v1.Session().run(g[0])) | (np.isnan(grad_output[0].asnumpy()) & np.isnan(tf.compat.v1.Session().run(g[0]))))
    assert np.all((grad_output[1].asnumpy() == tf.compat.v1.Session().run(g[1])) | (np.isnan(grad_output[1].asnumpy()) & np.isnan(tf.compat.v1.Session().run(g[1]))))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    grad_net = Grad(Net())                 
    grad_output = grad_net(Tensor(x), Tensor(w))                 
    a = tf.constant(value=x, dtype=tf.float32)
    b = tf.constant(value=w, dtype=tf.float32)
    z = tf.compat.v1.raw_ops.MulNoNan(x=a, y=b)
    g = tf.gradients(z, [a, b])
    assert np.all((grad_output[0].asnumpy() == tf.compat.v1.Session().run(g[0])) | (np.isnan(grad_output[0].asnumpy()) & np.isnan(tf.compat.v1.Session().run(g[0]))))
    assert np.all((grad_output[1].asnumpy() == tf.compat.v1.Session().run(g[1])) | (np.isnan(grad_output[1].asnumpy()) & np.isnan(tf.compat.v1.Session().run(g[1]))))

def test_grad_bcast():
    x = np.random.randn(1, 3, 3, 4).astype(np.float32)
    w = np.random.randn(1, 1, 3, 4).astype(np.float32)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    grad_net = Grad(Net())                 
    grad_output = grad_net(Tensor(x), Tensor(w))               
    a = tf.constant(value=x, dtype=tf.float32)
    b = tf.constant(value=w, dtype=tf.float32)
    z = tf.compat.v1.raw_ops.MulNoNan(x=a, y=b)
    g = tf.gradients(z, [a, b])
    assert np.all((grad_output[0].asnumpy() == tf.compat.v1.Session().run(g[0])) | (np.isnan(grad_output[0].asnumpy()) & np.isnan(tf.compat.v1.Session().run(g[0]))))
    assert np.all((grad_output[1].asnumpy() == tf.compat.v1.Session().run(g[1])) | (np.isnan(grad_output[1].asnumpy()) & np.isnan(tf.compat.v1.Session().run(g[1]))))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    grad_net = Grad(Net())                 
    grad_output = grad_net(Tensor(x), Tensor(w))                 
    a = tf.constant(value=x, dtype=tf.float32)
    b = tf.constant(value=w, dtype=tf.float32)
    z = tf.compat.v1.raw_ops.MulNoNan(x=a, y=b)
    g = tf.gradients(z, [a, b])
    assert np.all((grad_output[0].asnumpy() == tf.compat.v1.Session().run(g[0])) | (np.isnan(grad_output[0].asnumpy()) & np.isnan(tf.compat.v1.Session().run(g[0]))))
    assert np.all((grad_output[1].asnumpy() == tf.compat.v1.Session().run(g[1])) | (np.isnan(grad_output[1].asnumpy()) & np.isnan(tf.compat.v1.Session().run(g[1]))))


def test_error_type():
    x = np.ones((2, 2), dtype=bool)
    y = np.ones((2, 2), dtype=bool)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    with pytest.raises(TypeError):
        output = mul_no_nan(Tensor(x), Tensor(y))   

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    with pytest.raises(TypeError):
        output = mul_no_nan(Tensor(x), Tensor(y))


def test_bcast_error():
    x = np.random.randn(1, 3, 3, 4).astype(np.float32)
    y = np.random.randn(1, 1, 3, 2).astype(np.float32)
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    mul_no_nan = Net()
    with pytest.raises(ValueError):
        output = mul_no_nan(Tensor(x), Tensor(y))

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    mul_no_nan = Net()
    with pytest.raises(ValueError):
        output = mul_no_nan(Tensor(x), Tensor(y))
