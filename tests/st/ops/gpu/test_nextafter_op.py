import numpy as np
import pytest
import tensorflow as tf
import mindspore
import mindspore.context as context
from mindspore import Tensor
import mindspore.common.dtype as mstype 
from mindspore.common.api import ms_function
from mindspore.ops.functional import grad
import mindspore.ops.operations as op
import mindspore.nn as nn
from mindspore.ops import composite as C
tf.compat.v1.disable_eager_execution()


class NextAfterNet(nn.Cell):
    def __init__(self):
        super(NextAfterNet, self).__init__()
        self.nextafter = op.NextAfter()
    
    @ms_function
    def construct(self, x, y):
        return self.nextafter(x, y) 


def nextafter_graph(x1, x2):
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    net_msp = NextAfterNet()
    out_msp = net_msp(Tensor(x1), Tensor(x2))
    out_tf = tf.raw_ops.NextAfter(x1=tf.convert_to_tensor(x1),
                                  x2=tf.convert_to_tensor(x2))
    init = tf.compat.v1.global_variables_initializer()
    with tf.compat.v1.Session() as sess:
        sess.run(init)
        out_tf = sess.run(out_tf)
    assert (out_msp.asnumpy() == out_tf).all()


def nextafter_pynative(x1, x2):
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
    net_msp = NextAfterNet()
    out_msp = net_msp(Tensor(x1), Tensor(x2))
    out_tf = tf.raw_ops.NextAfter(x1=tf.convert_to_tensor(x1),
                                  x2=tf.convert_to_tensor(x2))
    init = tf.compat.v1.global_variables_initializer()
    with tf.compat.v1.Session() as sess:
        sess.run(init)
        out_tf = sess.run(out_tf)
    assert (out_msp.asnumpy() == out_tf).all()


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float32_graph():
    """
    Feature: ALL To ALL
    Description: test cases for nextafter
    Expectation: the result match to tensorflow
    """
    x = np.random.randn(1).astype(np.float32)
    y = np.random.randn(1).astype(np.float32)
    nextafter_graph(x, y)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float64_2D_graph():
    """
    Feature: ALL To ALL
    Description: test cases for nextafter
    Expectation: the result match to tensorflow
    """
    x = np.random.randn(2, 2).astype(np.float64)
    y = np.random.randn(2, 2).astype(np.float64)
    nextafter_graph(x, y)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float32_3D_graph():
    """
    Feature: ALL To ALL
    Description: test cases for nextafter
    Expectation: the result match to tensorflow
    """
    x = np.random.randn(3, 3, 3).astype(np.float32)
    y = np.random.randn(3, 3, 3).astype(np.float32)
    nextafter_graph(x, y)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float64_4D_graph():
    """
    Feature: ALL To ALL
    Description: test cases for nextafter
    Expectation: the result match to tensorflow
    """
    x = np.random.randn(4, 4, 4, 4).astype(np.float64)
    y = np.random.randn(4, 4, 4, 4).astype(np.float64)
    nextafter_graph(x, y)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float32_5D_graph():
    """
    Feature: ALL To ALL
    Description: test cases for nextafter
    Expectation: the result match to tensorflow
    """
    x = np.random.randn(5, 5, 5, 5, 5).astype(np.float32)
    y = np.random.randn(5, 5, 5, 5, 5).astype(np.float32)
    nextafter_graph(x, y)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float64_6D_graph():
    """
    Feature: ALL To ALL
    Description: test cases for nextafter
    Expectation: the result match to tensorflow
    """
    x = np.random.randn(6, 6, 6, 6, 6, 6).astype(np.float64)
    y = np.random.randn(6, 6, 6, 6, 6, 6).astype(np.float64)
    nextafter_graph(x, y)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float64_7D_graph():
    """
    Feature: ALL To ALL
    Description: test cases for nextafter
    Expectation: the result match to tensorflow
    """
    x = np.random.randn(7, 7, 7, 7, 7, 7, 7).astype(np.float64)
    y = np.random.randn(7, 7, 7, 7, 7, 7, 7).astype(np.float64)
    nextafter_graph(x, y)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float32_pynative():
    """
    Feature: ALL To ALL
    Description: test cases for nextafter
    Expectation: the result match to tensorflow
    """
    x = np.random.randn(1).astype(np.float32)
    y = np.random.randn(1).astype(np.float32)
    nextafter_pynative(x, y)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float64_2D_pynative():
    """
    Feature: ALL To ALL
    Description: test cases for nextafter
    Expectation: the result match to tensorflow
    """
    x = np.random.randn(2, 2).astype(np.float64)
    y = np.random.randn(2, 2).astype(np.float64)
    nextafter_pynative(x, y)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float32_3D_pynative():
    """
    Feature: ALL To ALL
    Description: test cases for nextafter
    Expectation: the result match to tensorflow
    """
    x = np.random.randn(3, 3, 3).astype(np.float32)
    y = np.random.randn(3, 3, 3).astype(np.float32)
    nextafter_pynative(x, y)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float64_4D_pynative():
    """
    Feature: ALL To ALL
    Description: test cases for nextafter
    Expectation: the result match to tensorflow
    """
    x = np.random.randn(4, 4, 4, 4).astype(np.float64)
    y = np.random.randn(4, 4, 4, 4).astype(np.float64)
    nextafter_pynative(x, y)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float32_5D_pynative():
    """
    Feature: ALL To ALL
    Description: test cases for nextafter
    Expectation: the result match to tensorflow
    """
    x = np.random.randn(5, 5, 5, 5, 5).astype(np.float32)
    y = np.random.randn(5, 5, 5, 5, 5).astype(np.float32)
    nextafter_pynative(x, y)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float64_6D_pynative():
    """
    Feature: ALL To ALL
    Description: test cases for nextafter
    Expectation: the result match to tensorflow
    """
    x = np.random.randn(6, 6, 6, 6, 6, 6).astype(np.float64)
    y = np.random.randn(6, 6, 6, 6, 6, 6).astype(np.float64)
    nextafter_pynative(x, y)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float64_7D_pynative():
    """
    Feature: ALL To ALL
    Description: test cases for nextafter
    Expectation: the result match to tensorflow
    """
    x = np.random.randn(7, 7, 7, 7, 7, 7, 7).astype(np.float64)
    y = np.random.randn(7, 7, 7, 7, 7, 7, 7).astype(np.float64)
    nextafter_pynative(x, y)
