import pytest
import numpy as np
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
import mindspore.ops as ops


class NetMatrixPower(nn.Cell):
    def __init__(self, n=0):
        super(NetMatrixPower, self).__init__()
        self.matrix_power = ops.MatrixPower(n)

    def construct(self, x):
        return self.matrix_power(x)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_matrix_power_fp32():
    """
    Feature: MatrixPower
    Description:  fp32 test cases for MatrixPower operator.
    Expectation: match to np benchmark.
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
    x_np = np.array([[[1.7641, 0.4002],
                      [2.2409, 1.8676]],
                     [[0.9501, -0.1514],
                      [0.4106, 0.1440]]]).astype(np.float32)
    x = Tensor(x_np)
    n = 10
    matrix_power = NetMatrixPower(n)
    output = matrix_power(x)
    expect = np.linalg.matrix_power(x_np, n)
    assert np.allclose(output.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_matrix_power_fp16():
    """
    Feature: MatrixPower
    Description:  fp16 test cases for MatrixPower operator.
    Expectation: match to np benchmark.
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
    x_np = np.array([[[1.7641, 0.4002],
                      [2.2409, 1.8676]],
                     [[0.9501, -0.1514],
                      [0.4106, 0.1440]]]).astype(np.float16)
    x = Tensor(x_np)
    n = 10
    matrix_power = NetMatrixPower(n)
    output = matrix_power(x)
    expect = np.linalg.matrix_power(x_np, n)
    assert np.allclose(output.asnumpy(), expect, 1e-3, 1e-3)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_matrix_power_fp32_negative_n():
    """
    Feature: MatrixPower
    Description:  fp32 test cases for MatrixPower operator with negative n.
    Expectation: match to np benchmark.
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
    x_np = np.array([[[1.7641, 0.4002],
                      [2.2409, 1.8676]],
                     [[0.9501, -0.1514],
                      [0.4106, 0.1440]]]).astype(np.float32)
    x = Tensor(x_np)
    n = -10
    matrix_power = NetMatrixPower(n)
    output = matrix_power(x)
    x_inv = np.linalg.inv(x_np)
    expect = np.linalg.matrix_power(x_inv, -n)
    assert np.allclose(output.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_matrix_power_fp32_n_1():
    """
    Feature: MatrixPower
    Description:  fp32 test cases for MatrixPower operator with n = 1.
    Expectation: match to np benchmark.
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
    x_np = np.array([[[1.7641, 0.4002],
                      [2.2409, 1.8676]],
                     [[0.9501, -0.1514],
                      [0.4106, 0.1440]]]).astype(np.float32)
    x = Tensor(x_np)
    n = 1
    matrix_power = NetMatrixPower(n)
    output = matrix_power(x)
    expect = x_np
    assert np.allclose(output.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_matrix_power_fp32_n_0():
    """
    Feature: MatrixPower
    Description:  fp32 test cases for MatrixPower operator with n = 0.
    Expectation: match to np benchmark.
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
    x_np = np.array([[[1.7641, 0.4002],
                      [2.2409, 1.8676]],
                     [[0.9501, -0.1514],
                      [0.4106, 0.1440]]]).astype(np.float32)
    x = Tensor(x_np)
    n = 0
    matrix_power = NetMatrixPower(n)
    output = matrix_power(x)
    expect = np.array([[[1, 0],
                        [0, 1]],
                       [[1, 0],
                        [0, 1]]]).astype(np.float32)
    assert np.allclose(output.asnumpy(), expect)
