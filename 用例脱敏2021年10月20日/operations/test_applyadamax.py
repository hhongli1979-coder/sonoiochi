from ..share.ops.primitive.applyadamax_ops import ApplyAdaMaxFactory
from ..share.ops.primitive.applyadamax_ops import ApplyAdaMax
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
from mindspore import Tensor
import numpy as np
import mindspore as ms
import pytest

'''
TEST_SUMMARY: test operator ApplyAdaMax, input_shape=(3, 3)
'''


def test_applyadamax_input_shape_3x3():
    fact = ApplyAdaMaxFactory(var_shape=(3, 3), m_shape=(3, 3), v_shape=(3, 3), beta1_power=0.1,
                              lr=0.001, beta1=0.1, beta2=0.1, epsilon=0.1, grad=(3, 3),
                              dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyAdaMax, input_shape=(16, 1024)
'''


def test_applyadamax_input_shape_16x1024():
    fact = ApplyAdaMaxFactory(var_shape=(16, 1024), m_shape=(16, 1024), v_shape=(16, 1024),
                              beta1_power=0.1, lr=0.001, beta1=0.1, beta2=0.1, epsilon=0.1,
                              grad=(16, 1024), dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyAdaMax, input_shape=(8, 16, 8)
'''


def test_applyadamax_input_shape_8x16x8():
    fact = ApplyAdaMaxFactory(var_shape=(8, 16, 8), m_shape=(8, 16, 8), v_shape=(8, 16, 8),
                              beta1_power=0.2, lr=0.002, beta1=0.1, beta2=0.1, epsilon=0.1,
                              grad=(8, 16, 8), dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyAdaMax, input_shape=(3, 3), dtype=fp16
'''


def test_applyadamax_input_shape_3x3_fp16():
    fact = ApplyAdaMaxFactory(var_shape=(3, 3), m_shape=(3, 3), v_shape=(3, 3), beta1_power=0.1,
                              lr=0.001, beta1=0.1, beta2=0.1, epsilon=0.1, grad=(3, 3),
                              dtype=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyAdaMax, m not equle with input_shape
'''


def test_applyadamax_input_shape_3x3_m_2x2():
    fact = ApplyAdaMaxFactory(var_shape=(3, 3), m_shape=(2, 2), v_shape=(3, 3), beta1_power=0.1,
                              lr=0.001, beta1=0.1, beta2=0.1, epsilon=0.1, grad=(3, 3),
                              dtype=np.float32)
    with pytest.raises(ValueError) as err:
        out = fact.forward_mindspore_impl()
    assert "For 'ApplyAdaMax', the 'm_shape' should be = var_shape: [3, 3], but got [2, 2]." in str(
        err.value)


'''
TEST_SUMMARY: test operator ApplyAdaMax, v not equle with input_shape
'''


def test_applyadamax_input_shape_3x3_v_2x2():
    fact = ApplyAdaMaxFactory(var_shape=(3, 3), m_shape=(3, 3), v_shape=(2, 2), beta1_power=0.1,
                              lr=0.001, beta1=0.1, beta2=0.1, epsilon=0.1, grad=(3, 3),
                              dtype=np.float32)
    with pytest.raises(ValueError) as err:
        out = fact.forward_mindspore_impl()
    assert "For 'ApplyAdaMax', the 'v_shape' should be = var_shape: [3, 3], but got [2, 2]." in str(
        err.value)


'''
TEST_SUMMARY: test operator ApplyAdaMax, grad not equle with input_shape 
'''


def test_applyadamax_input_shape_3x3_grad_2x2():
    fact = ApplyAdaMaxFactory(var_shape=(3, 3), m_shape=(3, 3), v_shape=(3, 3), beta1_power=0.1,
                              lr=0.001, beta1=0.1, beta2=0.1, epsilon=0.1, grad=(2, 2),
                              dtype=np.float32)
    with pytest.raises(ValueError) as err:
        out = fact.forward_mindspore_impl()
    assert "For 'ApplyAdaMax', the 'grad_shape' should be = var_shape: [3, 3], " \
           "but got [2, 2]." in str(err.value)


'''
TEST_SUMMARY: For 'ApplyAdaMax' the type of `var` should be Parameter
'''


# 忽略 PyNative 模式
@pytest.mark.parametrize("var", [1, (0.2,), [3], Tensor(0.1)])
def test_applyadamax_var_1(var):
    var = var
    m = Parameter(initializer(1, (3, 3), ms.float32), name="m")
    v = Parameter(initializer(1, (3, 3), ms.float32), name="v")
    beta1_power = Tensor([0.1], ms.float32)
    lr = Tensor([0.001], ms.float32)
    beta1 = Tensor([0.1], ms.float32)
    beta2 = Tensor([0.1], ms.float32)
    epsilon = Tensor([0.001], ms.float32)
    grad = Tensor(np.random.random((3, 3)), ms.float32)
    with pytest.raises(TypeError) as err:
        fact = ApplyAdaMaxFactory(var_shape=(3, 3), m_shape=(3, 3), v_shape=(3, 3), beta1_power=0.1,
                                  lr=0.001, beta1=0.1, beta2=0.1, epsilon=0.1, grad=(3, 3),
                                  dtype=np.float32)
        out = fact.forward_mindspore_impl_1(var=var, m=m, v=v, beta1_power=beta1_power, lr=lr,
                                            beta1=beta1, beta2=beta2, epsilon=epsilon, grad=grad)
    assert "should be a Parameter" in str(err.value)


'''
TEST_SUMMARY: For 'ApplyAdaMax' the type of `m` should be Parameter
'''


# 忽略 PyNative 模式
@pytest.mark.parametrize("m", [1, (0.2,), [3], Tensor(0.1)])
def test_applyadamax_m_1(m):
    var = Parameter(initializer(1, (3, 3), ms.float32), name="var")
    m = m
    v = Parameter(initializer(1, (3, 3), ms.float32), name="v")
    beta1_power = Tensor([0.1], ms.float32)
    lr = Tensor([0.001], ms.float32)
    beta1 = Tensor([0.1], ms.float32)
    beta2 = Tensor([0.1], ms.float32)
    epsilon = Tensor([0.001], ms.float32)
    grad = Tensor(np.random.random((3, 3)), ms.float32)
    with pytest.raises(TypeError) as err:
        fact = ApplyAdaMaxFactory(var_shape=(3, 3), m_shape=(3, 3), v_shape=(3, 3), beta1_power=0.1,
                                  lr=0.001, beta1=0.1, beta2=0.1, epsilon=0.1, grad=(3, 3),
                                  dtype=np.float32)
        out = fact.forward_mindspore_impl_1(var=var, m=m, v=v, beta1_power=beta1_power, lr=lr,
                                            beta1=beta1, beta2=beta2, epsilon=epsilon, grad=grad)
    assert "should be a Parameter" in str(err.value)


'''
TEST_SUMMARY: For 'ApplyAdaMax' the type of `v` should be Parameter
'''


# 忽略 PyNative 模式
@pytest.mark.parametrize("v", [1, (0.2,), [3], Tensor(0.1)])
def test_applyadamax_v_1(v):
    var = Parameter(initializer(1, (3, 3), ms.float32), name="var")
    m = Parameter(initializer(1, (3, 3), ms.float32), name="m")
    v = v
    beta1_power = Tensor([0.1], ms.float32)
    lr = Tensor([0.001], ms.float32)
    beta1 = Tensor([0.1], ms.float32)
    beta2 = Tensor([0.1], ms.float32)
    epsilon = Tensor([0.001], ms.float32)
    grad = Tensor(np.random.random((3, 3)), ms.float32)
    with pytest.raises(TypeError) as err:
        fact = ApplyAdaMaxFactory(var_shape=(3, 3), m_shape=(3, 3), v_shape=(3, 3), beta1_power=0.1,
                                  lr=0.001, beta1=0.1, beta2=0.1, epsilon=0.1, grad=(3, 3),
                                  dtype=np.float32)
        out = fact.forward_mindspore_impl_1(var=var, m=m, v=v, beta1_power=beta1_power, lr=lr,
                                            beta1=beta1, beta2=beta2, epsilon=epsilon, grad=grad)
    assert "should be a Parameter" in str(err.value)


'''
TEST_SUMMARY: For 'ApplyAdaMax' the type of `beta1_power` should be tensor in construct
'''


def test_applyadamax_beta1_power_num():
    var = Parameter(initializer(1, (3, 3), ms.float32), name="var")
    m = Parameter(initializer(1, (3, 3), ms.float32), name="m")
    v = Parameter(initializer(1, (3, 3), ms.float32), name="v")
    grad = Tensor(np.random.random((3, 3)), ms.float32)
    beta1_power = 1
    lr = Tensor([0.001], ms.float32)
    beta1 = Tensor([0.1], ms.float32)
    beta2 = Tensor([0.1], ms.float32)
    epsilon = Tensor([0.001], ms.float32)
    with pytest.raises(TypeError):
        net = ApplyAdaMax(var, m, v)
        optimizer = net(beta1_power, lr, beta1, beta2, epsilon, grad)


'''
TEST_SUMMARY: For 'ApplyAdaMax' the type of `lr` should be tensor in construct
'''


def test_applyadamax_lr_num():
    var = Parameter(initializer(1, (3, 3), ms.float32), name="var")
    m = Parameter(initializer(1, (3, 3), ms.float32), name="m")
    v = Parameter(initializer(1, (3, 3), ms.float32), name="v")
    grad = Tensor(np.random.random((3, 3)), ms.float32)
    beta1_power = Tensor([0.1], ms.float32)
    lr = 1
    beta1 = Tensor([0.1], ms.float32)
    beta2 = Tensor([0.1], ms.float32)
    epsilon = Tensor([0.001], ms.float32)
    with pytest.raises(TypeError):
        net = ApplyAdaMax(var, m, v)
        optimizer = net(beta1_power, lr, beta1, beta2, epsilon, grad)


'''
TEST_SUMMARY: For 'ApplyAdaMax' the type of `beta1` should be tensor in construct
'''


def test_applyadamax_beta1_num():
    var = Parameter(initializer(1, (3, 3), ms.float32), name="var")
    m = Parameter(initializer(1, (3, 3), ms.float32), name="m")
    v = Parameter(initializer(1, (3, 3), ms.float32), name="v")
    grad = Tensor(np.random.random((3, 3)), ms.float32)
    beta1_power = Tensor([0.1], ms.float32)
    lr = Tensor([0.001], ms.float32)
    beta1 = 1
    beta2 = Tensor([0.1], ms.float32)
    epsilon = Tensor([0.001], ms.float32)
    with pytest.raises(TypeError):
        net = ApplyAdaMax(var, m, v)
        optimizer = net(beta1_power, lr, beta1, beta2, epsilon, grad)


'''
TEST_SUMMARY: For 'ApplyAdaMax' the type of `beta2` should be tensor in construct
'''


def test_applyadamax_beta2_num():
    var = Parameter(initializer(1, (3, 3), ms.float32), name="var")
    m = Parameter(initializer(1, (3, 3), ms.float32), name="m")
    v = Parameter(initializer(1, (3, 3), ms.float32), name="v")
    grad = Tensor(np.random.random((3, 3)), ms.float32)
    beta1_power = Tensor([0.1], ms.float32)
    lr = Tensor([0.001], ms.float32)
    beta1 = Tensor([0.1], ms.float32)
    beta2 = 1
    epsilon = Tensor([0.001], ms.float32)
    with pytest.raises(TypeError):
        net = ApplyAdaMax(var, m, v)
        optimizer = net(beta1_power, lr, beta1, beta2, epsilon, grad)


'''
TEST_SUMMARY: For 'ApplyAdaMax' the type of `epsilon` should be tensor in construct
'''


def test_applyadamax_epsilon_num():
    var = Parameter(initializer(1, (3, 3), ms.float32), name="var")
    m = Parameter(initializer(1, (3, 3), ms.float32), name="m")
    v = Parameter(initializer(1, (3, 3), ms.float32), name="v")
    grad = Tensor(np.random.random((3, 3)), ms.float32)
    beta1_power = Tensor([0.1], ms.float32)
    lr = Tensor([0.001], ms.float32)
    beta1 = Tensor([0.1], ms.float32)
    beta2 = Tensor([0.1], ms.float32)
    epsilon = 1
    with pytest.raises(TypeError):
        net = ApplyAdaMax(var, m, v)
        optimizer = net(beta1_power, lr, beta1, beta2, epsilon, grad)


'''
TEST_SUMMARY: For 'ApplyAdaMax' the type of `grad` should be in [Tensor[Float16], Tensor[Float32]]
GREPH_MODE-->TypeError, PYNATIVE_MODE-->ValueError
'''


def test_applyadamax_grad_1():
    var = Parameter(initializer(1, (3, 3), ms.float32), name="var")
    m = Parameter(initializer(1, (3, 3), ms.float32), name="m")
    v = Parameter(initializer(1, (3, 3), ms.float32), name="v")
    grad = 1
    beta1_power = Tensor([0.1], ms.float32)
    lr = Tensor([0.001], ms.float32)
    beta1 = Tensor([0.1], ms.float32)
    beta2 = Tensor([0.1], ms.float32)
    epsilon = Tensor([0.001], ms.float32)
    with pytest.raises((TypeError, ValueError)):
        net = ApplyAdaMax(var, m, v)
        optimizer = net(beta1_power, lr, beta1, beta2, epsilon, grad)


'''
TEST_SUMMARY: For 'ApplyAdaMax' the type of `grad` should be in [Tensor[Float16], Tensor[Float32]]
'''


def test_applyadamax_grad_list():
    var = Parameter(initializer(1, (3, 3), ms.float32), name="var")
    m = Parameter(initializer(1, (3, 3), ms.float32), name="m")
    v = Parameter(initializer(1, (3, 3), ms.float32), name="v")
    grad = [1, 2]
    beta1_power = Tensor([0.1], ms.float32)
    lr = Tensor([0.001], ms.float32)
    beta1 = Tensor([0.1], ms.float32)
    beta2 = Tensor([0.1], ms.float32)
    epsilon = Tensor([0.001], ms.float32)
    with pytest.raises(TypeError):
        net = ApplyAdaMax(var, m, v)
        optimizer = net(beta1_power, lr, beta1, beta2, epsilon, grad)
