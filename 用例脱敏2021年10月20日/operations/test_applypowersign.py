from ..share.ops.primitive.applypowersign_ops import ApplyPowerSignFactory
from ..share.meta import AnyNetFactory
from ..share.ops.primitive.applypowersign_ops import ApplyPowerSign
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
from mindspore import Tensor
import numpy as np
import mindspore as ms
import pytest

'''
TEST_SUMMARY: test operator ApplyPowerSign, input_shape=(8, )
'''


def test_applypowersign_input_shape_8():
    fact = ApplyPowerSignFactory(var_shape=(8,), m_shape=(8,), lr=0.0001, logbase=0.1,
                                 sign_decay=0.99, beta=0.9,
                                 grad=(8,), dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyPowerSign, input_shape=(16, 1024)
'''


def test_applypowersign_input_shape_16x1024_fp16():
    fact = ApplyPowerSignFactory(var_shape=(16, 1024), m_shape=(16, 1024), lr=0.001, logbase=0.2,
                                 sign_decay=0.1,
                                 beta=0.99, grad=(16, 1024), dtype=np.float16, dtype1=ms.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyPowerSign, input_shape=(8, 16, 8)
'''


def test_applypowersign_input_shape_8x16x8_fp16():
    fact = ApplyPowerSignFactory(var_shape=(8, 16, 8), m_shape=(8, 16, 8), lr=1e-3, logbase=0.01,
                                 sign_decay=0.5,
                                 beta=0.1, grad=(8, 16, 8), dtype=np.float16, dtype1=ms.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyPowerSign, var fp16, lr fp32
'''


def test_applypowersign_input_fp16_lr_fp32():
    fact = ApplyPowerSignFactory(var_shape=(16, 1024), m_shape=(16, 1024), lr=0.001, logbase=0.2,
                                 sign_decay=0.1,
                                 beta=0.99, grad=(16, 1024), dtype=np.float16, dtype1=ms.float32)
    with pytest.raises(RuntimeError):
        fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyPowerSign, var fp32, lr fp16
'''


def test_applypowersign_input_fp32_lr_fp16():
    fact = ApplyPowerSignFactory(var_shape=(16, 1024), m_shape=(16, 1024), lr=0.001, logbase=0.2,
                                 sign_decay=0.1,
                                 beta=0.99, grad=(16, 1024), dtype=np.float32, dtype1=ms.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator applypowersign, input_shape=(32, 125,256)
'''


def test_applypowersign_input_shape_32x125x256():
    fact = ApplyPowerSignFactory(var_shape=(32, 125, 256), m_shape=(32, 125, 256), lr=1e-5,
                                 logbase=0.1, sign_decay=0.3,
                                 beta=0.1, grad=(32, 125, 256), dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator applypowersign, input_shape=(32, 125,256,125)
'''


def test_applypowersign_input_shape_32x125x256x125():
    fact = ApplyPowerSignFactory(var_shape=(32, 125, 256, 125), m_shape=(32, 125, 256, 125),
                                 lr=0.009, logbase=0.99,
                                 sign_decay=0.5, beta=5, grad=(32, 125, 256, 125), dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator applypowersign, input_shape=(32, 125,256,125)
'''


def test_applypowersign_input_shape_32x125x256x125x2():
    fact = ApplyPowerSignFactory(var_shape=(32, 125, 256, 125, 2), m_shape=(32, 125, 256, 125, 2),
                                 lr=0.009, logbase=3,
                                 sign_decay=0.5, beta=5, grad=(32, 125, 256, 125, 2),
                                 dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator applypowersign, input_shape=(32, 125,256)
'''


def test_applypowersign_input_shape_8x16x8_neg():
    fact = ApplyPowerSignFactory(var_shape=(8, 16, 8), m_shape=(8, 16, 8), lr=-0.001, logbase=-0.1,
                                 sign_decay=-0.5,
                                 beta=-0.05, grad=(8, 16, 8), dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY: test operator ApplyPowerSign, input_shape=(8, 16, 8)
For 'ApplyPowerSign' type of `var` should be in [Tensor[Float16], Tensor[Float32]]
'''


def test_applypowersign_exception_dtype_float64():
    fact = ApplyPowerSignFactory(var_shape=(8, 16, 8), m_shape=(8, 16, 8), lr=1e-3, logbase=0.01,
                                 sign_decay=0.5,
                                 beta=0.1, grad=(8, 16, 8), dtype=np.float64)
    with pytest.raises(TypeError) as  err:
        fact.forward_mindspore_impl()
    assert "For 'ApplyPowerSign', the type of 'var' should be one of Tensor[Float16]," \
           " Tensor[Float32], but got Ref[Tensor(F64)] ." in str(err.value)


'''
TEST_SUMMARY: test operator ApplyPowerSign, input_shape=(8, 16, 8)
For 'ApplyPowerSign' type of `var` should be in [Tensor[Float16], Tensor[Float32]]
'''


def test_applypowersign_exception_dtype_int32():
    fact = ApplyPowerSignFactory(var_shape=(8, 16, 8), m_shape=(8, 16, 8), lr=1e-3, logbase=0.01,
                                 sign_decay=0.5,
                                 beta=0.1, grad=(8, 16, 8), dtype=np.int32)
    with pytest.raises(RuntimeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: test operator ApplyPowerSign, input_shape=(8, 16, 8)
For 'ApplyPowerSign' the `m_shape` should be equal to var_shape
'''


def test_applypowersign_exception_m_shape():
    fact = ApplyPowerSignFactory(var_shape=(8, 16, 8), m_shape=(7, 16, 8), lr=1e-3, logbase=0.01,
                                 sign_decay=0.5,
                                 beta=0.1, grad=(8, 16, 8), dtype=np.float32)
    with pytest.raises(ValueError) as  err:
        fact.forward_mindspore_impl()
    assert "For 'ApplyPowerSign', the 'm_shape' should be = var_shape: [8, 16, 8], " \
           "but got [7, 16, 8]." in str(err.value)


'''
TEST_SUMMARY: test operator ApplyPowerSign, input_shape=(8, 16, 8)
For 'ApplyPowerSign' the `grad_shape` should be equal to var_shape
'''


def test_applypowersign_exception_grad():
    fact = ApplyPowerSignFactory(var_shape=(8, 16, 8), m_shape=(8, 16, 8), lr=1e-3, logbase=0.01,
                                 sign_decay=0.5,
                                 beta=0.1, grad=(7, 16, 8), dtype=np.float32)
    with pytest.raises(ValueError) as  err:
        fact.forward_mindspore_impl()
    assert "For 'ApplyPowerSign', the 'grad_shape' should be = var_shape: [8, 16, 8], " \
           "but got [7, 16, 8]." in str(err.value)


'''
TEST_SUMMARY: For 'applypowersign' the type of `var` should be Parameter
'''


# 忽略 PyNative 模式
@pytest.mark.parametrize("var", [1, (0.2,), [3], Tensor(0.1)])
def test_applypowersign_var_type(var):
    var = var
    m = Parameter(initializer(1, (16, 256), ms.float32), name="m")
    lr = Tensor([0.001], ms.float32)
    logbase = Tensor([0.1], ms.float32)
    sign_decay = Tensor([0.1], ms.float32)
    beta = Tensor([0.1], ms.float32)
    grad = Tensor(np.random.random((16, 256)), ms.float32)
    net = ApplyPowerSign(var, m, lr, logbase, sign_decay, beta)
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError) as err:
        fact(grad)
    assert "should be a Parameter" in str(err.value)


'''
TEST_SUMMARY: For 'applypowersign the type of `m` should be Parameter
'''


# 忽略 PyNative 模式
@pytest.mark.parametrize("m", [1, (0.2,), [3], Tensor(0.1)])
def test_applypowersign_m_type(m):
    var = Parameter(initializer(1, (16, 125), ms.float32), name="var")
    m = m
    lr = Tensor([0.001], ms.float32)
    logbase = Tensor([0.1], ms.float32)
    sign_decay = Tensor([0.1], ms.float32)
    beta = Tensor([0.1], ms.float32)
    grad = Tensor(np.random.random((16, 125)), ms.float32)
    net = ApplyPowerSign(var, m, lr, logbase, sign_decay, beta)
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError) as err:
        fact(grad)
    assert "should be a Parameter" in str(err.value)


'''
TEST_SUMMARY:  For 'ApplyPowerSign' the `lr's rank` should be an int and must less or equal to 1
'''


def test_applypowersign_exception_lr_list():
    fact = ApplyPowerSignFactory(var_shape=(8, 16, 8), m_shape=(8, 16, 8), lr=[0.001], logbase=0.01,
                                 sign_decay=0.5,
                                 beta=0.1, grad=(8, 16, 8), dtype=np.float32)
    with pytest.raises(ValueError) as err:
        fact.forward_mindspore_impl()
    assert "`lr's rank` in `ApplyPowerSign` should be an int and must <= 1, " \
           "but got `2` with type `int`." in str(err.value)


'''
TEST_SUMMARY: For 'ApplyPowerSign' the `lr's rank` should be an int and must less or equal to 1
'''


def test_applypowersign_exception_lr_tuple():
    fact = ApplyPowerSignFactory(var_shape=(8, 16, 8), m_shape=(8, 16, 8), lr=(0.001,),
                                 logbase=0.01, sign_decay=0.5,
                                 beta=0.1, grad=(8, 16, 8), dtype=np.float32)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: "For 'ApplyPowerSign' the `beta's rank` should be an int 
'''


def test_applypowersign_exception_beta_str():
    fact = ApplyPowerSignFactory(var_shape=(8, 16, 8), m_shape=(8, 16, 8), lr=0.001, logbase=0.01,
                                 sign_decay=0.5,
                                 beta=(1,), grad=(8, 16, 8), dtype=np.float32)
    with pytest.raises(ValueError) as err:
        fact.forward_mindspore_impl()
    assert "`beta's rank` in `ApplyPowerSign` should be an int and must <= 1, " \
           "but got `2` with type `int`." in str(err.value)


'''
TEST_SUMMARY: "For 'ApplyPowerSign' the `beta's rank` should be an int 
'''


def test_applypowersign_exception_beta_list():
    fact = ApplyPowerSignFactory(var_shape=(8, 16, 8), m_shape=(8, 16, 8), lr=0.001, logbase=0.01,
                                 sign_decay=0.5,
                                 beta=[0.1, ], grad=(8, 16, 8), dtype=np.float32)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:For 'ApplyPowerSign' the `logbase's rank` should be an int
'''


def test_applypowersign_exception_logbase_tuple():
    fact = ApplyPowerSignFactory(var_shape=(8, 16, 8), m_shape=(8, 16, 8), lr=0.001,
                                 logbase=(0.01,), sign_decay=0.5,
                                 beta=0.1, grad=(8, 16, 8), dtype=np.float32)
    with pytest.raises(ValueError) as err:
        fact.forward_mindspore_impl()
    assert "`logbase's rank` in `ApplyPowerSign` should be an int and must <= 1, " \
           "but got `2` with type `int`." in str(err.value)


'''
TEST_SUMMARY:For 'ApplyPowerSign' the `logbase's rank` should be an int
'''


def test_applypowersign_exception_logbase_list():
    fact = ApplyPowerSignFactory(var_shape=(8, 16, 8), m_shape=(8, 16, 8), lr=0.001, logbase=[0.01],
                                 sign_decay=0.5,
                                 beta=0.1, grad=(8, 16, 8), dtype=np.float32)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: For 'ApplyPowerSign' the `sign_decay's rank` should be an int
'''


def test_applypowersign_exception_sign_decay_list():
    fact = ApplyPowerSignFactory(var_shape=(8, 16, 8), m_shape=(8, 16, 8), lr=0.001, logbase=0.01,
                                 sign_decay=[8],
                                 beta=0.1, grad=(8, 16, 8), dtype=np.float32)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:For 'ApplyPowerSign' the `sign_decay's rank` should be an int
'''


def test_applypowersign_exception_sign_decay_tuple():
    fact = ApplyPowerSignFactory(var_shape=(8, 16, 8), m_shape=(8, 16, 8), lr=0.001, logbase=0.01,
                                 sign_decay=(8,),
                                 beta=0.1, grad=(8, 16, 8), dtype=np.float32)
    with pytest.raises(ValueError) as err:
        fact.forward_mindspore_impl()
    assert "`sign_decay's rank` in `ApplyPowerSign` should be an int and must <= 1, " \
           "but got `2` with type `int`." in str(err.value)
