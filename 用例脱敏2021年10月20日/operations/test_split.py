from ..share.ops.primitive.split_ops import SplitFactory
from ..share.meta import AnyNetFactory
from ..share.ops.primitive.split_ops import Split
from mindspore import Tensor
import numpy as np
import mindspore.ops.operations as op
from ..share.utils import allclose_nparray
import mindspore as ms
import pytest

'''
TEST_SUMMARY:test operator split with input shape 4, output_num 2, axis 0 and data_type float32
'''


def test_split_input_4_output_num_2_axis_0():
    fact = SplitFactory(input_shape=(4,), output_num=2, axis=0)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator split with input shape 4x2, output_num 1, axis 0 and data_type float32
'''


def test_split_input_4_2_output_num_2_axis_0():
    fact = SplitFactory(input_shape=(4, 2), output_num=1, axis=0)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator split with input shape 6x4x22, output_num 2, axis 1 and data_type float32
'''


def test_split_input_6x4x22_output_num_2_axis_1():
    fact = SplitFactory(input_shape=(6, 4, 22), output_num=2, axis=1)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator split with input shape 32x192x56x56, output_num 32, axis 1 and
data_type float32
'''


def test_split_input_32x192x56x56_output_num_32_axis_1():
    fact = SplitFactory(input_shape=(32, 192, 56, 56), output_num=32, axis=1, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator split with input shape 32x5624x12x2, output_num 6, axis -2 and
 data_type float16
'''


def test_split_input_32x56x24x12x2_output_num_6_axis_neg():
    fact = SplitFactory(input_shape=(32, 56, 24, 12, 2), output_num=6, axis=-2, dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator split with input shape 24x12x2x6x8x1,output_num 4,axis -6 and 
data_type int32
'''


def test_split_input_24x12x2x6x8x1_output_num_4_axis_neg():
    fact = SplitFactory(input_shape=(24, 12, 2, 6, 8, 1), output_num=4, axis=-6, dtype=np.int32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator split with input shape 32x24x12x2x6x8x1, output_num 1, 
axis 1 and data_type uint32, TF is not suported uint32.
'''


def test_split_input_32x24x12x2x6x8x1_output_num_2_axis_7():
    fact = SplitFactory(input_shape=(32, 24, 12, 2, 6, 8, 1), output_num=1, axis=1, dtype=np.uint32)
    fact.forward_mindspore_impl()
    fact.grad_mindspore_impl()


'''
TEST_SUMMARY:test operator split with input shape (1260, 12, 2), output_num 1260, axis 0 and 
data_type float32, split的反向是concat, output_num的时候要拆成多个concat
'''


# 忽略 Ascend 环境
def test_split_input_1260_12_2_output_num_1260_axis_0_grad():
    fact = SplitFactory(input_shape=(1260, 12, 2), output_num=1260, axis=0)
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator split with input shape [1260x12 200x12x2 12x200x2x1 200x12x2x1x2], 
output_num [1260 40 10 2], axis [0 0 1 -3] and data_type float32
split output_num 超过63的时候，以63为单位，增加splitV,进行计算
'''


def test_split_input_output_num_greater_63():
    fact = SplitFactory(input_shape=(1260, 12), output_num=1260, axis=0)
    fact.forward_cmp()

    fact = SplitFactory(input_shape=(200, 12, 2), output_num=40, axis=0)
    fact.forward_cmp()

    fact = SplitFactory(input_shape=(12, 200, 2, 1), output_num=40, axis=1)
    fact.forward_cmp()

    fact = SplitFactory(input_shape=(200, 12, 2, 1, 2), output_num=2, axis=-3)
    fact.forward_cmp()


'''
TEST_SUMMARY:split算子测试，参数设置为默认值
'''


def test_split_input_4_param_default_output_num_1_axis_0():
    input_data = np.random.randn(4, ).astype(np.float32)
    net1 = op.Split()
    fact1 = AnyNetFactory(net1)
    out1 = fact1(Tensor(input_data))

    net2 = op.Split(axis=0, output_num=1)
    fact2 = AnyNetFactory(net2)
    out2 = fact2(Tensor(input_data))
    allclose_nparray(out1[0].asnumpy(), out2[0].asnumpy(), 0.001, 0.001)


'''
TEST_SUMMARY:test operator split with axis is out of the range [-len(input_x.shape()), 
len(input_x.shape())), input shape 4x2, output_num 2, axis 3 and data_type float32
'''


def test_split_exception_input_4_2_output_num_2_axis_greater_legth():
    fact = SplitFactory(input_shape=(4, 2), output_num=2, axis=3)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()

    fact = SplitFactory(input_shape=(4, 2), output_num=2, axis=-3)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator split with the output_num is [less than 0, equal 0 ,float],
input shape 4x2, output_num -1, axis 0 and data_type float32
'''


def test_split_exception_input_4_2_output_num_neg1_axis_0():
    fact = SplitFactory(input_shape=(4, 2), output_num=-1, axis=0)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()

    fact = SplitFactory(input_shape=(4, 2), output_num=-2, axis=0)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()

    fact = SplitFactory(input_shape=(4, 2), output_num=0, axis=0)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()

    fact = SplitFactory(input_shape=(4, 2), output_num=2.0, axis=0)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator split with the dimension which to split cannot be evenly divided 
by output_num , input shape 4x2, output_num 3, axis 0 and data_type float32
'''


def test_split_exception_input_4_2_output_num_not_divided_input0_4():
    fact = SplitFactory(input_shape=(4, 2), output_num=3, axis=0)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()

    fact = SplitFactory(input_shape=(4, 2), output_num=5, axis=0)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()

    fact = SplitFactory(input_shape=(4, 2), output_num=3, axis=-1)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator split with axis is not int, input shape 4x2, output_num 2, axis 1.0 and
 data_type float32
'''


def test_split_exception_input_4_2_output_num_2_axis_exception():
    fact = SplitFactory(input_shape=(4, 2), output_num=2, axis=1.0)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()

    fact = SplitFactory(input_shape=(4, 2), output_num=2, axis='str')
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator split with input shape 6x4x22, output_num 2, axis 1 and data_type bool
'''


def test_split_input_6x4x22_output_num_2_axis_1_dtype_exception():
    fact = SplitFactory(input_shape=(6, 4, 22), output_num=2, axis=1, dtype=np.bool)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator split with input shape 6x4x22, output_num 2, axis 1 and data_type bool
'''


# 忽略 Ascend CPU 环境
def test_split_input_6x4x22_output_num_2_axis_1_dtype_bool():
    fact = SplitFactory(input_shape=(6, 4, 22), output_num=2, axis=1, dtype=np.bool)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator split with input is not tensor, input is [none / int(3) / list /tuple],
 output_num 2, axis is str and data_type float32
'''


def test_split_exception_input_is_not_tensor_none_output_num_2_axis_0():
    input_data = None
    net = Split(axis=1, output_num=2)
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(input_data)

    input_data = 3
    net = Split(axis=1, output_num=2)
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(input_data)

    input_data = [[1, 2, 3, 4], [1, 2, 3, 4]]
    net = Split(axis=1, output_num=2)
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(input_data)

    input_data = ((1, 2, 3, 4), (1, 2, 3, 4))
    net = Split(axis=1, output_num=2)
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(input_data)


'''
TEST_SUMMARY:test operator split with input is not tensor, axis is [str float native list 
tuple tensor], output_num 0, and data_type float32
'''


@pytest.mark.parametrize("axis", ["1", -1.0, (0.1,), [0.1], Tensor(2)])
def test_split_exception_input_axis_exception(axis):
    fact = SplitFactory(input_shape=(4, 2), output_num=0, axis=axis)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator split with input is not tensor, output_num is 
[str float native list tuple tensor], axis 0, and data_type float32
'''


@pytest.mark.parametrize("output_num", ["1", -1.0, (0.1,), [0.1], Tensor(2)])
def test_split_exception_input_output_num_exception(output_num):
    fact = SplitFactory(input_shape=(4, 2), output_num=output_num, axis=0)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test op split with input shape 32x768x7x7,output_num 32,axis 1 and data_type Int64
'''


def test_split_input_32x768x7x7_output_num_32_axis_1_int64():
    fact = SplitFactory(input_shape=(32, 768, 7, 7), output_num=32, axis=1, dtype=np.int64)
    ms_out = fact.forward_mindspore_impl()
    std_out = fact.forward_tensorflow_impl()
    num1 = len(ms_out)
    for index in range(0, num1):
        assert ms_out[index].dtype == ms.int64
        allclose_nparray(std_out[index], ms_out[index].asnumpy(), 0.001, 0.001)
    ms_grad = fact.grad_mindspore_impl()
    std_grad = fact.grad_tensorflow_impl()
    num2 = len(ms_grad)
    for index in range(0, num2):
        assert ms_grad[index].dtype == np.int64
        allclose_nparray(std_grad[index], ms_grad[index], 0.001, 0.001)


'''
TEST_SUMMARY:test op split with input shape 5d, output_num 66, axis -2 and dtype float16
'''


def test_split_input_5d_output_num_66_axis_neg():
    fact = SplitFactory(input_shape=(32, 56, 24, 132, 2), output_num=66, axis=-2, dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test op split with input shape 5d, output_num 65, axis 4 and dtype float16
'''


def test_split_input_5d_output_num_65_axis_4():
    fact = SplitFactory(input_shape=(32, 56, 24, 6, 130), output_num=65, axis=4, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test op split with input shape 5d, output_num 126, axis 2 and dtype int32
'''


def test_split_input_5d_output_num_126_axis_2():
    fact = SplitFactory(input_shape=(32, 56, 126, 6, 1), output_num=126, axis=2, dtype=np.int32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test op split with input shape 5d, output_num 64, axis 1 and dtype int64
'''


def test_split_input_5d_output_num_64_axis_1():
    fact = SplitFactory(input_shape=(32, 192, 3, 6, 2), output_num=64, axis=1, dtype=np.int64)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test op split with input shape 5d, output_num 68, axis 0 and dtype uint32
TF is not suported uint32.
'''


def test_split_input_5d_output_num_68_axis_0():
    fact = SplitFactory(input_shape=(136, 2, 3, 6, 2), output_num=68, axis=0, dtype=np.uint32)
    fact.forward_mindspore_impl()
    fact.grad_mindspore_impl()


'''
TEST_SUMMARY:test op split with input shape 6d, output_num 67, axis 6
'''


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int32, np.int64])
def test_split_input_6d_output_num_67_axis_5(dtype):
    fact = SplitFactory(input_shape=(32, 2, 3, 6, 2, 134), output_num=67, axis=5, dtype=dtype)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test op split with input shape 6d, output_num 67, axis 6
'''


# 忽略 Ascend 环境
def test_split_input_6d_output_num_67_axis_5_dtype_fp64():
    fact = SplitFactory(input_shape=(32, 2, 3, 6, 2, 134), output_num=67, axis=5, dtype=np.float64)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test op split with input shape 7d, output_num 67, axis 6
'''


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int32, np.int64])
def test_split_input_7d_output_num_67_axis_6(dtype):
    fact = SplitFactory(input_shape=(32, 2, 3, 6, 2, 1, 67), output_num=67, axis=6, dtype=dtype)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test op split with input shape 4d, output_num 76, axis -1 and dtype int32
'''


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int32, np.int64])
def test_split_input_4d_output_num_76_axis_neg(dtype):
    fact = SplitFactory(input_shape=(2, 3, 6, 304), output_num=76, axis=-1, dtype=dtype)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test op split with input shape 3d, output_num 76, axis -1 and dtype float16
'''


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int32, np.int64])
def test_split_input_3d_output_num_70_axis_1(dtype):
    fact = SplitFactory(input_shape=(2, 350, 3), output_num=70, axis=1, dtype=dtype)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test op split with input shape 2d, output_num 76, axis -1 and dtype float32
'''


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int32, np.int64])
def test_split_input_2d_output_num_130_axis_1(dtype):
    fact = SplitFactory(input_shape=(2, 390), output_num=130, axis=1, dtype=dtype)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test op split with input shape 2d, output_num 76, axis -1 and dtype float16
'''


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int32, np.int64])
def test_split_input_1d_output_num_126_axis_0(dtype):
    fact = SplitFactory(input_shape=(504,), output_num=126, axis=0, dtype=dtype)
    fact.forward_cmp()
    fact.grad_cmp()
