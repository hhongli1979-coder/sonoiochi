from ..share.ops.primitive.pow_ops import PowFactory
from ..share.meta import AnyNetFactory
from ..share.ops.primitive.pow_ops import Pow
from ..share.utils import allclose_nparray
from mindspore.common.tensor import Tensor
import mindspore as ms
import pytest
import numpy as np
import mindspore.ops.operations as op
from mindspore.nn import Cell
from ..share.meta import MetaFactory

'''
TEST_SUMMARY:pow算子测试，input 25x51
'''


def test_pow_input_25x51():
    exp_np = 2.000000
    fact = PowFactory(input_shape=(25, 51), exp=exp_np, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:pow算子测试，input (64, 96, 128)x512
'''


def test_pow_input_nx512():
    for n in (64, 96, 128):
        exp_np = 2.000000
        fact = PowFactory(input_shape=(n, 512), exp=exp_np, dtype=np.float16)
        fact.forward_cmp()
        fact.grad_cmp()


'''
TEST_SUMMARY:pow算子测试，input (256, 512)
'''


def test_pow_input_256_512():
    exp_np = 2
    fact = PowFactory(input_shape=(256, 512), exp=exp_np, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:pow算子测试，input (512, 256)
'''


def test_pow_input_512_256():
    exp_np = np.absolute(np.random.randn())
    fact = PowFactory(input_shape=(512, 256), exp=exp_np, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:pow算子测试，input (512, 256),tensorflow不支持Int8
'''


def test_pow_input_512_256_int8():
    exp_np = np.absolute(np.random.randn(), dtype=np.float32)
    fact = PowFactory(input_shape=(256, 512), exp=Tensor(exp_np), dtype=np.int8)
    fact.forward_mindspore_impl()
    out = fact.forward_mindspore_impl()
    fact.output_grad_np = np.random.randn(*(out.shape)).astype(np.float32)
    fact.grad_mindspore_impl()


'''
TEST_SUMMARY:pow算子测试，input (512, 256)，tensorflow不支持UInt8
'''


def test_pow_input_256_512_uint8():
    exp_np = np.absolute(np.random.randn(), dtype=np.float16)
    fact = PowFactory(input_shape=(256, 512), exp=Tensor(exp_np), dtype=np.uint8)
    fact.forward_mindspore_impl()
    out = fact.forward_mindspore_impl()
    fact.output_grad_np = np.random.randn(*(out.shape)).astype(np.float16)
    fact.grad_mindspore_impl()


'''
TEST_SUMMARY:pow算子测试，input (512, 256)，tensorflow不支持Int64
'''


def test_pow_input_256_512_int64():
    exp_np = np.absolute(np.random.randn(), dtype=np.float16)
    fact = PowFactory(input_shape=(256, 512), exp=Tensor(exp_np), dtype=np.int64)
    fact.forward_mindspore_impl()
    out = fact.forward_mindspore_impl()
    fact.output_grad_np = np.random.randn(*(out.shape)).astype(np.float16)
    fact.grad_mindspore_impl()


'''
TEST_SUMMARY:pow算子测试，input=-1.35, exp=2.35
'''


def test_pow_input_scalar_exp_scalar_invalid():
    fact = PowFactory(input_shape=(1, 1), exp=2.35, dtype=np.float32)
    fact.input = -1.35
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:pow算子测试，input (3, 5, 2, 2), exp ()
'''


def test_pow_input_3x5x2x2_exp_tensor():
    exp_np = np.absolute(np.random.randn())
    fact = PowFactory(input_shape=(3, 5, 2, 2), exp=exp_np, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:pow算子测试，input (3, 5, 2, 2, 12)
'''


def test_pow_input_3x5x2x2x12_exp_2():
    fact = PowFactory(input_shape=(3, 5, 2, 2, 12), exp=2.00000, dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:pow算子测试，input (3, 5, 2, 2, 12, 2)
'''


def test_pow_input_3x5x2x2x1x1_exp_bool():
    fact = PowFactory(input_shape=(3, 5, 2, 2, 12, 2), exp=True, dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:pow算子测试，input (3, 5, 2, 2, 12, 2, 32)
'''


def test_pow_input_3x5x2x2x12x2x32_exp_tensor():
    exp_np = np.absolute(np.random.randn(), dtype=np.float16)
    fact = PowFactory(input_shape=(3, 5, 2, 2, 12, 2, 32), exp=Tensor(exp_np), dtype=np.float16)
    fact.forward_cmp()
    fact.exp = exp_np.astype(np.float16)
    out_tf = fact.grad_tensorflow_impl()
    fact.exp = Tensor(exp_np.astype(np.float16))
    out_ms = fact.grad_mindspore_impl()
    allclose_nparray(out_tf, out_ms, 0.001, 0.001)


'''
TEST_SUMMARY:pow算子测试，input (2, 2), exp (3, 2)
'''


def test_pow_input_exp_not_broadcastable():
    exp_np = np.random.randn(3, 2).astype(np.float32)
    fact = PowFactory(input_shape=(2, 2), exp=Tensor(exp_np, ms.float32))
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:pow算子测试，input (1), exp ()
'''


def test_pow_input_1_scalar():
    exp_np = np.absolute(np.random.randn(), dtype=np.float16)
    fact = PowFactory(input_shape=(1,), exp=Tensor(exp_np), dtype=np.float32)
    fact.forward_cmp()
    fact.exp = exp_np.astype(np.float32)
    out_tf = fact.grad_tensorflow_impl()
    fact.exp = Tensor(fact.exp)
    out_ms = fact.grad_mindspore_impl()
    allclose_nparray(out_tf, out_ms, 0.0001, 0.0001)


'''
TEST_SUMMARY:pow算子测试，input (1), exp (1)
'''


def test_pow_input_1_1():
    exp_np = np.abs(np.random.randn(1))
    fact = PowFactory(input_shape=(1,), exp=Tensor(exp_np, ms.int32))
    fact.forward_cmp()
    fact.exp = exp_np.astype(np.float32)
    out_tf = fact.grad_tensorflow_impl()
    fact.exp = Tensor(fact.exp)
    out_ms = fact.grad_mindspore_impl()
    allclose_nparray(out_tf, out_ms, 0.0001, 0.0001)


'''
TEST_SUMMARY:pow算子测试，input (1), exp 2.0
'''


def test_pow_input_scalar_negative_exp_scalar_positive_2():
    exp = 2.0
    fact = PowFactory(input_shape=(1,), exp=exp, dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:pow算子测试，input (1), exp (2.5)
'''


def test_pow_input_scalar_negative_exp_scalar_positive():
    exp = 2.5
    fact = PowFactory(input_shape=(1,), exp=exp, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:pow算子测试，input (2, 2), exp (3, 2)
'''


def test_pow_input_exp_broadcastable_2d():
    exp_np = np.random.randn(1, 2).astype(np.float32)
    fact = PowFactory(input_shape=(2, 2), exp=Tensor(exp_np, ms.float32))
    out = fact.forward_mindspore_impl()
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out, 0.0001, 0.0001)

    fact.exp = exp_np.astype(np.float32)
    out_tf_grad = fact.grad_tensorflow_impl()
    fact.exp = Tensor(fact.exp)
    out_ms_grad = fact.grad_mindspore_impl()
    allclose_nparray(out_tf_grad, out_ms_grad, 0.0001, 0.0001)


'''
TEST_SUMMARY:pow算子测试，input (2, 2, 1, 1), exp (1, 2, 3, 2)
'''


def test_pow_input_exp_broadcastable_4d():
    exp_np = np.random.randn(1, 2, 3, 2).astype(np.float32)
    fact = PowFactory(input_shape=(2, 2, 1, 1), exp=Tensor(exp_np, ms.float32))
    out = fact.forward_mindspore_impl()
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out, 0.0001, 0.0001)

    fact.exp = exp_np.astype(np.float32)
    out_tf_grad = fact.grad_tensorflow_impl()
    fact.exp = Tensor(fact.exp)
    out_ms_grad = fact.grad_mindspore_impl()
    allclose_nparray(out_tf_grad, out_ms_grad, 0.0001, 0.0001)


'''
TEST_SUMMARY:pow算子测试，input 3.0, exp tensor 
'''


def test_pow_input_num_exp_tensor():
    class Net(Cell, MetaFactory):
        def __init__(self, input_np):
            super(Net, self).__init__()
            MetaFactory.__init__(self)
            self.pow = op.Pow()
            self.input_np = input_np

        def construct(self, exp):
            return self.pow(input_np, exp)

    input_np = 3.0
    exp = Tensor(2, dtype=ms.float32)
    pow_net = Net(input_np)
    out = pow_net(exp)

    fact = PowFactory(input_shape=(1,), exp=Tensor(2, dtype=ms.float32))
    fact.input_np = np.array([3.0]).astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf[0], out.asnumpy(), 0.001, 0.001)


'''
TEST_SUMMARY:pow算子测试，input bool, exp tensor 
'''


def test_pow_input_bool_exp_tensor():
    class Net(Cell, MetaFactory):
        def __init__(self, input_np):
            super(Net, self).__init__()
            MetaFactory.__init__(self)
            self.pow = op.Pow()
            self.input_np = input_np

        def construct(self, exp):
            return self.pow(input_np, exp)

    input_np = True
    exp = Tensor(2, dtype=ms.float32)
    net = Net(input_np)
    out = net(exp)

    fact = PowFactory(input_shape=(1,), exp=Tensor(2, dtype=ms.float32))
    fact.input_np = np.array([1]).astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf[0], out.asnumpy(), 0.001, 0.001)


'''
TEST_SUMMARY:pow算子测试，input (2, 2), exp Tensor(True)
'''


def test_pow_input_exp_tensor_bool():
    exp = Tensor(True, ms.bool_)
    fact = PowFactory(input_shape=(2, 2), exp=exp)
    fact.forward_cmp()

    fact.exp = fact.exp.asnumpy().astype(np.float32)
    out_tf = fact.grad_tensorflow_impl()
    fact.exp = exp
    out_ms = fact.grad_mindspore_impl()
    allclose_nparray(out_tf, out_ms, 0.001, 0.001)


'''
TEST_SUMMARY:pow算子测试，input (2, 2), exp True
'''


def test_pow_input_exp_bool():
    fact = PowFactory(input_shape=(2, 2), exp=False)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:pow算子测试，input True, exp False
'''


def test_pow_input_bool_exp_bool():
    net = Pow(exp=False)
    fact = AnyNetFactory(net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(input_x=True)


'''
TEST_SUMMARY:pow异常算子测试，input array, list, tuple
'''


def test_pow_input_array_list_tuple():
    net = Pow(exp=2.35)
    fact = AnyNetFactory(net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(np.array([1.0, 2.0, 4.0]))

    net = Pow(exp=2.35)
    fact = AnyNetFactory(net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(tuple(np.array([1.0, 2.0, 4.0])))

    net = Pow(exp=2.35)
    fact = AnyNetFactory(net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(list(np.array([1.0, 2.0, 4.0])))


'''
TEST_SUMMARY:pow算子异常测试，input_shape should 
be in Tensor[Float16], Tensor[Float32],Tensor[Int8], Tensor[Uint8],Tensor[Int32], for gpu and ascend
'''


def test_pow_input_float64_for_ascend():
    fact = PowFactory(input_shape=(512, 256), exp=2.000000, dtype=np.float64)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:pow算子异常测试，input_shape should 
be in Tensor[Float16], Tensor[Float32],Tensor[Int8], Tensor[Uint8],Tensor[Int32], for cpu
'''


def test_pow_input_float64_for_cpu_gpu():
    fact = PowFactory(input_shape=(512, 256), exp=2.000000, dtype=np.float64)
    fact.forward_cmp()
    fact.grad_cmp()
