import numpy as np
import pytest
from mindspore import Tensor
from mindspore.common.parameter import Parameter
from ..share.ops.primitive.scatterndupdate_ops import ScatterNdUpdateFactory
from ..share.meta import AnyNetFactory
from ..share.ops.primitive.scatterndupdate_ops import ScatterNdUpdate
from ..share.utils import allclose_nparray

'''
TEST_SUMMARY: test scatterndupdate with input shape (245520,) update_shape=(256,) and
indices_shape=(256,1) np.float32 forward
'''


def test_scatterndupdate_input_245520_update_256_indice_256x1():
    fact = ScatterNdUpdateFactory(input_shape=(245520,), update_shape=(256,),
                                  indices_shape=(256, 1), use_locking=None)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test scatterndupdate with input shape (1024, 517, 6, 6) update_shape=(2,517, 6, 6)
and indices_shape=(2, 1)  np.float32 forward
'''


def test_scatterndupdate_input_1024x517x6x6_update_2x517x6x6_indice_2x1_f32():
    fact = ScatterNdUpdateFactory(input_shape=(1024, 517, 6, 6), update_shape=(2, 517, 6, 6),
                                  indices_shape=(2, 1),
                                  use_locking=False)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test scatterndupdate with input shape (1024, 517, 6, 6) update_shape=(2,517, 6, 6)
and indices_shape=(2, 1)  np.int8 forward
'''


# 忽略 CPU 环境
def test_scatterndupdate_input_1024x517x6x6_update_2x517x6x6_indice_2x1_int8():
    fact = ScatterNdUpdateFactory(input_shape=(1024, 517, 6, 6), update_shape=(2, 517, 6, 6),
                                  indices_shape=(2, 1), use_locking=None, dtype=np.int8,
                                  dtype1=np.int8)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test scatterndupdate with input shape (245520,) update_shape=(256,) and
indices_shape=(256,1) np.bool forward
'''


# 忽略 CPU 环境
def test_scatterndupdate_input_245520_update_256_indice_256x1_bool():
    fact = ScatterNdUpdateFactory(input_shape=(245520,), update_shape=(256,),
                                  indices_shape=(256, 1), use_locking=None,
                                  dtype=np.bool_, dtype1=np.bool_)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test scatterndupdate with input shape (245520,) update_shape=(256,)
and indices_shape=(256,1), implicit type conversion
'''


# 忽略 CPU GPU 环境
def test_scatterndupdate_input_3d_5d_and_implicit_conversion():
    fact = ScatterNdUpdateFactory(input_shape=(128, 16, 16), update_shape=(16, 16, 16),
                                  indices_shape=(16, 1), use_locking=None,
                                  dtype=np.float32, dtype1=np.float16)
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.0001, 0.0001)

    fact = ScatterNdUpdateFactory(input_shape=(64, 32, 8, 8, 16), update_shape=(4, 8, 8, 16),
                                  indices_shape=(4, 2), use_locking=None,
                                  dtype=np.float32, dtype1=np.int32)
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.0001, 0.0001)


'''
TEST_SUMMARY: test scatterndupdate with input shape (245520,) update_shape=(256,) and
indices_shape=(256,1) np.float32 update is not tensor  forward
'''


def test_scatterndupdate_input_245520_update_not_tensor_256_indice_256x1():
    input_shape = (245520,)
    indices_shape = (256, 1)
    indices_np = np.random.randint(np.min(input_shape),
                                   size=indices_shape).astype(np.int32)
    input_param = Parameter(Tensor(np.ones((input_shape), dtype=np.float32)), name="global_step")
    net = ScatterNdUpdate(use_locking=None, input_param=input_param)
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(Tensor(indices_np), True)


'''
TEST_SUMMARY: test scatterndupdate with input shape (245520,) update_shape=(256,) and
indices_shape=(256,1) not int32   forward
'''


def test_scatterndupdate_input_245520_update_256_indice_not_int32_256x1():
    input_shape = (245520,)
    indices_shape = (256, 1)
    update_shape = (256,)
    dtype = np.float32
    update_np = np.random.randn(*update_shape).astype(dtype)
    indices_np = np.random.randint(np.min(input_shape),
                                   size=indices_shape).astype(np.int8)
    input_param = Parameter(Tensor(np.ones((input_shape), dtype=np.float32)), name="global_step")
    net = ScatterNdUpdate(use_locking=None, input_param=input_param)
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(Tensor(indices_np), Tensor(update_np))


'''
TEST_SUMMARY: test scatterndupdate with input shape (245520,) update_shape=(256,) and
indices_shape=(256,1) np.float32 use_locking is int
'''


def test_scatterndupdate_use_locking_int():
    fact = ScatterNdUpdateFactory(input_shape=(1024, 517, 6, 6),
                                  update_shape=(2, 517, 6, 6),
                                  indices_shape=(2, 1), use_locking=1,
                                  dtype=np.float32,
                                  dtype1=np.float32)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: test scatterndupdate with input shape (1024, 517, 6, 6) update_shape=(2,517, 6, 6)
and indices_shape=(2, 1)  np.float64 forward
'''


# 忽略 Ascend 环境
def test_scatterndupdate_input_float64_updates_float64_exclude_ascend():
    fact = ScatterNdUpdateFactory(input_shape=(1024, 517, 6, 6), update_shape=(2, 517, 6, 6),
                                  indices_shape=(2, 1), use_locking=None, dtype=np.float64,
                                  dtype1=np.float64)
    fact.forward_cmp()
    fact.grad_cmp()


# 忽略 CPU GPU 环境
def test_scatterndupdate_input_float64_updates_float64():
    fact = ScatterNdUpdateFactory(input_shape=(1024, 517, 6, 6), update_shape=(2, 517, 6, 6),
                                  indices_shape=(2, 1), use_locking=None, dtype=np.float64,
                                  dtype1=np.float64)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: test scatterndupdate with input shape (245520,) update_shape=(256,) and
indices_shape=(256,1) indices is list or update is list
'''


def test_scatterndupdate_indices_list_update_list():
    update_np = [1, 1]
    indices_np = np.random.randint(np.min((245520,)), size=(256, 1)).astype(np.int8)
    input_param = Parameter(Tensor(np.ones((245520,), dtype=np.float32)), name="global_step")
    net = ScatterNdUpdate(use_locking=None, input_param=input_param)
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(Tensor(indices_np), update_np)

    update_np = np.random.randn(256, ).astype(np.float32)
    indices_np = [1, 1]
    net = ScatterNdUpdate(use_locking=None, input_param=input_param)
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(indices_np, Tensor(update_np))


'''
TEST_SUMMARY: test scatterndupdate with input shape (245520,) update_shape=(256,) and indices_shape=(256,1), implicit type conversion unnormal
'''


# 忽略 CPU 环境
def test_scatterndupdate_input_and_updates_implicit_conversion_unnormal():
    fact = ScatterNdUpdateFactory(input_shape=(245520,), update_shape=(256,),
                                  indices_shape=(256, 1), use_locking=None,
                                  dtype=np.float16, dtype1=np.float32)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: test scatterndupdate with update_shape unnormal, 
updates_shape != indices_shape[:-1] + x_shape[indices_shape[-1]:]
'''


# 忽略 CPU 环境
def test_scatterndupdate_update_shape_unnormal():
    fact = ScatterNdUpdateFactory(input_shape=(32, 16, 16, 32), update_shape=(2, 2),
                                  indices_shape=(2, 2), use_locking=None,
                                  dtype=np.float32, dtype1=np.float32)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()
