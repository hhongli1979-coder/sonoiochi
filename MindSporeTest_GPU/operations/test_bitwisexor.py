from ..share.ops.primitive.cholesky_ops import CholeskyMock
from ..share.ops.primitive.cholesky_ops import Cholesky
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
from mindspore import Tensor
import numpy as np
import mindspore as ms
import pytest
from mindspore.common import dtype as mstype


def test_cholesky_2D_fp32():

    x = np.random.rand(3,3).astype(np.float32)
    x = np.dot(x, x.transpose())
    x = x + x.T
    input = Tensor(x,mstype.float32)
    fact = CholeskyMock(inputs=[input])
    fact.loss =0.00001
    fact.forward_cmp()
    fact.grad_cmp()

def test_cholesky_2D_fp32_upper():

    x = np.random.rand(3,3).astype(np.float32)
    x = np.dot(x, x.transpose())
    x = x + x.T
    input = Tensor(x,mstype.float32)
    fact = CholeskyMock(inputs=[input], lower=False)
    fact.loss =0.00001
    fact.forward_cmp()
    fact.grad_cmp()

def test_cholesky_2D_fp32_upper_error():

    x = np.random.rand(3,3).astype(np.float32)
    x = np.dot(x, x.transpose())
    x = x + x.T
    input = Tensor(x,mstype.float32)
    fact = CholeskyMock(inputs=[input], lower=2.2)
    fact.loss =0.00001
    fact.forward_cmp()
    fact.grad_cmp()

def test_cholesky_2D_fp32_clean():

    x = np.random.rand(3,3).astype(np.float32)
    x = np.dot(x, x.transpose())
    x = x + x.T
    input = Tensor(x,mstype.float32)
    fact = CholeskyMock(inputs=[input], lower=False, clean=False)
    fact.loss =0.00001
    fact.forward_cmp()
    fact.grad_cmp()

def test_cholesky_2D_fp32_clean_error():

    x = np.random.rand(3,3).astype(np.float32)
    x = np.dot(x, x.transpose())
    x = x + x.T
    input = Tensor(x,mstype.float32)
    fact = CholeskyMock(inputs=[input], lower=False, clean=1.3)
    fact.loss =0.00001
    fact.forward_cmp()
    fact.grad_cmp()


def test_cholesky_3D_fp32():
    x1 = np.random.rand(3, 3).astype(np.float32)
    x1 = np.dot(x1, x1.transpose())
    x2 = np.random.rand(3, 3).astype(np.float32)
    x2 = np.dot(x2, x2.transpose())
    x = np.array([x1, x2])
    input = Tensor(x,mstype.float32)
    fact = CholeskyMock(inputs=[input])
    fact.forward_cmp()
    fact.grad_cmp()

def test_cholesky_3D_fp64():
    x1 = np.random.rand(3, 3).astype(np.float64)
    x1 = np.dot(x1, x1.transpose())
    x2 = np.random.rand(3, 3).astype(np.float64)
    x2 = np.dot(x2, x2.transpose())
    x = np.array([x1, x2])
    input = Tensor(x,mstype.float64)
    fact = CholeskyMock(inputs=[input])
    fact.loss =0.000001
    fact.forward_cmp()
    fact.grad_cmp()

def test_cholesky_4D_fp32():
    x = []
    for i in range(8):
        tmp = np.random.rand(3, 3).astype(np.float32)
        tmp = np.dot(tmp, tmp.transpose())
        tmp = tmp + tmp.T
        x.append(tmp)
    x = np.concatenate(x)
    x = x.reshape(2,4,3,3)
    input = Tensor(x,mstype.float32)
    fact = CholeskyMock(inputs=[input])
    fact.loss =0.0005
    fact.forward_cmp()
    fact.grad_cmp()

def test_cholesky_5D_fp32():
    x = []
    for i in range(8):
        tmp = np.random.rand(5, 5).astype(np.float32)
        tmp = np.random.rand(5, 5).astype(np.float32)
        tmp = np.dot(tmp, tmp.transpose())
        tmp = tmp + tmp.T
        x.append(tmp)
    x = np.concatenate(x).reshape(2,2,2,5,5)
    input = Tensor(x,mstype.float32)
    fact = CholeskyMock(inputs=[input])
    fact.loss =0.0005
    fact.forward_cmp()
    fact.grad_cmp()

def test_cholesky_6D_fp32():
    x = []
    for i in range(16):
        tmp = np.random.rand(5, 5).astype(np.float32)
        tmp = np.dot(tmp, tmp.transpose())
        tmp = tmp + tmp.T
        x.append(tmp)
    x = np.concatenate(x).reshape(2,2,2,2,5,5)
    input = Tensor(x,mstype.float32)
    fact = CholeskyMock(inputs=[input])
    fact.loss =0.0005
    fact.forward_cmp()
    fact.grad_cmp()

def test_cholesky_7D_fp32():
    x = []
    for i in range(32):
        tmp = np.random.rand(4, 4).astype(np.float32)
        tmp = np.random.rand(4, 4).astype(np.float32)
        tmp = np.dot(tmp, tmp.transpose())
        tmp = tmp + tmp.T
        x.append(tmp)
    x = np.array(x).reshape(2,2,2,2,2,4,4)
    input = Tensor(x,mstype.float32)
    fact = CholeskyMock(inputs=[input])
    fact.loss =0.0005
    fact.forward_cmp()
    fact.grad_cmp()

""" int32"""
def test_cholesky_2D_int32():

    x = np.random.rand(3,3).astype(np.int32)
    input = Tensor(x,mstype.int32)
    fact = CholeskyMock(inputs=[input])
    fact.forward_cmp()
    fact.grad_cmp()

""" int64"""
def test_cholesky_2D_int64():

    x = np.random.rand(3,3).astype(np.int64)
    input = Tensor(x,mstype.int64)
    fact = CholeskyMock(inputs=[input])
    fact.forward_cmp()
    fact.grad_cmp()

""" not square"""
def test_cholesky_2D_fp32_not_square():

    x = np.random.rand(3,4).astype(np.float32)
    input = Tensor(x)
    fact = CholeskyMock(inputs=[input])
    fact.forward_cmp()
    fact.grad_cmp()

""" not square"""
def test_cholesky_2D_fp32_difshape():

    x = np.random.rand(3,3).astype(np.float32)
    x = np.dot(x, x.transpose())
    x = x + x.T
    grad = np.random.rand(4,4).astype(np.float32)
    grad = np.dot(grad, grad.transpose())
    grad = grad + grad.T
    input = Tensor(x)
    fact = CholeskyMock(inputs=[input], grads=[grad])
    fact.forward_cmp()
    fact.grad_cmp()

""" not square"""
def test_cholesky_2D_fp32_diftype():
    x = np.random.rand(3, 3).astype(np.float32)
    x = np.dot(x, x.transpose())
    x = x + x.T
    grad = np.random.rand(3, 3).astype(np.float64)
    grad = np.dot(grad, grad.transpose())
    grad = grad + grad.T
    input = Tensor(x)
    fact = CholeskyMock(inputs=[input], grads=[grad])
    fact.forward_cmp()
    fact.grad_cmp()

if __name__ == "__main__":
    test_cholesky_0D_fp32()