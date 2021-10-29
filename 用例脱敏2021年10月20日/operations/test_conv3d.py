from ..share.ops.primitive import Conv3dFactory
from ..share.meta import AnyNetFactory
from ..share.ops.primitive.conv3d_ops import Conv3dnet
from ..share.utils import allclose_nparray
from mindspore import Tensor
import numpy as np
import pytest
import torch

'''
TEST_SUMMARY:test op conv3d with stride is int for tbe MS_COMPILER_OP_LEVEL and
MS_COMPILER_CACHE_PATH
'''


# 忽略 Ascend 环境
def test_conv3d_input_32x8x32x32x32_env_cache_path():
    fact = Conv3dFactory(input_shape=(32, 8, 32, 32, 32), out_channel=8,
                         kernal_size=(4, 6, 2), stride=5, data_format="NCDHW")
    with pytest.raises(RuntimeError) as excp:
        fact.forward_cmp()
    assert "Invalid environment variable 'MS_COMPILER_CACHE_PATH'" in str(excp.value)


'''
TEST_SUMMARY:test op conv3d,input shape=(32, 3, 10, 32, 32),out_channel=3,kernal_size=(4, 6, 2)
'''


def test_conv3d_input_32x3x10x32x32_out_channel_3_ksize_4x6x2():
    fact = Conv3dFactory(input_shape=(32, 3, 10, 32, 32), out_channel=3,
                         kernal_size=(4, 6, 2))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test op conv3d with stride is tuple and len is 3
'''


def test_conv3d_input_32x8x32x32x32_stride_tuple_3():
    fact = Conv3dFactory(input_shape=(32, 8, 32, 32, 32), out_channel=8,
                         kernal_size=(4, 6, 2), stride=(5, 4, 9), data_format="NCDHW")
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test op conv3d with stride is tuple and len is 3, pad=3
'''


def test_conv3d_input_32x8x32x32x32_stride_tuple_pad_3_pad_mode_pad():
    fact = Conv3dFactory(input_shape=(32, 8, 32, 32, 32), out_channel=8,
                         kernal_size=(4, 6, 5), stride=(5, 4, 9), pad=3, pad_mode='pad')
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test op conv3d with stride is tuple and len is 5
'''


def test_conv3d_stride_value_tuple_5():
    fact = Conv3dFactory(input_shape=(32, 16, 10, 32, 32),
                         out_channel=3, kernal_size=(3, 4, 5), stride=(1, 2, 3, 3, 2))
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test op conv3d with stride is int
'''


def test_conv3d_input_32x8x32x32x32_stride_int():
    fact = Conv3dFactory(input_shape=(32, 8, 32, 32, 32), out_channel=8,
                         kernal_size=(4, 6, 2), stride=5, data_format="NCDHW")
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test op conv3d with input_dtype is float32, and weight type is float32
'''


def test_conv3d_input_32x8x32x32x32_input_weight_type_fp32():
    fact = Conv3dFactory(input_shape=(32, 8, 32, 32, 32), out_channel=8,
                         kernal_size=(4, 6, 2), stride=(5, 4, 9), dtype=np.float32,
                         weight_dtype=np.float32, data_format="NCDHW")
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test op conv3d with dilation is tuple (1, 4, 9)
'''


def test_conv3d_input_32x8x32x32x32_dilation_tuple_1_4_9():
    fact = Conv3dFactory(input_shape=(32, 8, 32, 32, 32), out_channel=8,
                         kernal_size=(4, 3, 4), dilation=(1, 4, 3), pad=2)
    fact.loss = 0.005
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test op conv3d with dilation is tuple (1, 4, 9) and group is 2
'''


def test_conv3d_input_32x8x32x32x32_dilation_1_4_9_group_1():
    fact = Conv3dFactory(input_shape=(32, 8, 32, 32, 32), out_channel=8,
                         kernal_size=(4, 5, 4), dilation=(1, 4, 9), group=1, pad=3)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test op conv3d with dilation is tuple (1, 1, 1, 1, 1)
'''


def test_conv3d_input_32x8x32x32x32_dilation_tuple_1_1_1_1_1():
    fact = Conv3dFactory(input_shape=(32, 8, 32, 32, 32), out_channel=8,
                         kernal_size=(4, 6, 2), dilation=(1, 1, 1, 1, 1))
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test op conv3d with dilation is tuple (1, 1, 1)
'''


def test_conv3d_input_32x8x32x32x32_dilation_tuple_1_1_1():
    fact = Conv3dFactory(input_shape=(32, 8, 32, 32, 32), out_channel=8,
                         kernal_size=(4, 6, 4), dilation=(1, 1, 1), pad=3)
    fact.loss = 0.005
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test op conv3d with dilation is (2, 2, 2)
dilation shape[0] only support value 1 current
'''


def test_conv3d_input_dilation_2_2_2():
    fact = Conv3dFactory(input_shape=(32, 16, 10, 32, 32), out_channel=3,
                         kernal_size=(2, 3, 2), dilation=(2, 2, 2))
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3d with kernel_size is int
'''


def test_conv3d_kernel_size_int_8():
    input_np = np.random.randn(3, 16, 5, 7, 8).astype(np.float16)
    weight_np = np.random.randn(33, 16, 2, 2, 2).astype(np.float16)
    net_ms = Conv3dnet(out_channel=33, kernel_size=2)
    fact = AnyNetFactory(net_ms)
    out = fact(Tensor(input_np), Tensor(weight_np))

    weight_py = torch.from_numpy(weight_np.astype(np.float32))
    net_torch = torch.nn.Conv3d(in_channels=16, out_channels=33, kernel_size=2, bias=False)
    net_torch.register_parameter('weight', torch.nn.Parameter(weight_py))
    inputs = torch.from_numpy(input_np.astype(np.float32))
    fact_torch = net_torch(inputs)

    allclose_nparray(fact_torch.detach().numpy().astype(np.float16), out.asnumpy(), 0.001, 0.001)


'''
TEST_SUMMARY:test operator conv3d with pad_mode is valid and pad value is not 0
when pad is not 0, pad_mode should be set as 'pad'
'''


def test_conv3d_pad_mode_valid_pad_not_0():
    fact = Conv3dFactory(input_shape=(16, 3, 20, 64, 32), out_channel=6, kernal_size=(4, 6, 4),
                         stride=(3, 4, 5), pad=3, pad_mode='valid')
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3d with pad_mode is valid and same value is not 0
when pad is not 0, pad_mode should be set as 'pad'
'''


def test_conv3d_pad_mode_same_pad_not_0():
    fact = Conv3dFactory(input_shape=(16, 3, 20, 64, 32), out_channel=6, kernal_size=(4, 6, 4),
                         stride=(3, 4, 5), pad=3, pad_mode='same')
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3d with pad_mode is valid
'''


def test_conv3d_pad_mode_valid_pad_0():
    fact = Conv3dFactory(input_shape=(16, 3, 20, 64, 32), out_channel=6, kernal_size=(4, 6, 4),
                         stride=(3, 4, 5), pad=0, pad_mode='valid')
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3d with pad_mode is same
'''


def test_conv3d_pad_mode_same_pad_0():
    fact = Conv3dFactory(input_shape=(16, 3, 20, 64, 32), out_channel=6, kernal_size=(4, 6, 4),
                         stride=(3, 4, 5), pad=0, pad_mode='same')
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3d with pad is int 8
'''


def test_conv3d_pad_int_5():
    fact = Conv3dFactory(input_shape=(16, 3, 20, 64, 32), out_channel=6, kernal_size=(7, 6, 6),
                         stride=(3, 4, 5), pad=5)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3d with pad is tuple and len is 3
'''


def test_conv3d_pad_tuple_len_3():
    fact = Conv3dFactory(input_shape=(16, 3, 20, 64, 32), out_channel=3, kernal_size=(4, 5, 6),
                         pad=(2, 3, 4), pad_mode='pad')
    fact.loss = 0.005
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3d with pad is tuple and len is 6
'''


def test_conv3d_pad_tuple_len_6():
    fact = Conv3dFactory(input_shape=(3, 32, 10, 32, 32), out_channel=3, kernal_size=(4, 5, 6),
                         pad=(2, 1, 2, 3, 4, 5), pad_mode='pad')
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3d with group is int
'''


def test_conv3d_group_int():
    fact = Conv3dFactory(input_shape=(16, 32, 10, 32, 32), out_channel=8, kernal_size=(4, 6, 5),
                         group=4)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3d with kernal_size is 2d, or 4d
'kernel_size' should be an positive int number or a tuple of three positive int numbers
'''


def test_conv3d_kernel_size_2d_4d():
    with pytest.raises(ValueError):
        Conv3dFactory(input_shape=(16, 32, 10, 32, 32), out_channel=32, kernal_size=(9, 10))

    with pytest.raises(ValueError):
        Conv3dFactory(input_shape=(16, 32, 10, 32, 32), out_channel=32, kernal_size=(3, 2, 3, 2))


'''
TEST_SUMMARY:test operator conv3d with pad is int and larger than kernal_size[0],kernal_size[1],
and kernal_size[2]
pad_d belonging [0, kernel_size_d), pad_h belonging [0, kernel_size_h),pad_w belonging [0, k_size_w)
'''


def test_conv3d_pad_int_8_larger_than_kernal_size():
    fact = Conv3dFactory(input_shape=(16, 3, 20, 64, 32), out_channel=6, kernal_size=(4, 9, 10),
                         stride=(3, 4, 5), pad=8)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()

    fact = Conv3dFactory(input_shape=(16, 3, 20, 64, 32), out_channel=6, kernal_size=(4, 1, 4),
                         stride=(3, 4, 5), pad=2)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()

    fact = Conv3dFactory(input_shape=(16, 3, 20, 64, 32), out_channel=6, kernal_size=(4, 3, 1),
                         stride=(3, 4, 5), pad=2)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3d with in_channel can not divisible by group
For 'Conv3D' the `x_shape[1] / group` should be == w_shape[1]
'''


def test_conv3d_in_channel_not_divisible_group():
    input_x = Tensor(np.ones([16, 3, 10, 32, 32]).astype(np.float16))
    weight_np = Tensor(np.ones([32, 3, 4, 3, 3]).astype(np.float16))
    with pytest.raises(ValueError):
        net = Conv3dnet(out_channel=32, kernel_size=(4, 3, 3), group=2)
        fact = AnyNetFactory(net)
        fact(input_x, Tensor(weight_np))


'''
TEST_SUMMARY:test operator conv3d with group greater than out_channel
Group must not be larger than x channel and filter channel
'''


def test_conv3d_group_larger_than_out_channel():
    fact = Conv3dFactory(input_shape=(32, 8, 10, 32, 32), out_channel=7, kernal_size=(4, 6, 5),
                         group=8)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3d with pad is not 6d
pad should be an int or tuple and len == 6
'''


def test_conv3d_pad_not_6d():
    with pytest.raises(ValueError):
        Conv3dnet(out_channel=32, kernel_size=(4, 3, 3), mode=1, pad_mode='pad', pad=(2, 3, 4, 5),
                  stride=1, dilation=1, group=1, data_format='NCDHW')

    with pytest.raises(ValueError):
        Conv3dnet(out_channel=32, kernel_size=(4, 3, 3), mode=1, pad_mode='pad',
                  pad=(1, 2, 3, 4, 5, 6, 1), stride=1, dilation=1, group=1, data_format='NCDHW')


'''
TEST_SUMMARY: test operator conv3d, pad is tuple and dtype is float
pad should be an positive int number or a tuple of six int numbers
'''


def test_conv3d_pad_tuple_dtype_float():
    with pytest.raises(TypeError):
        Conv3dnet(out_channel=32, kernel_size=(4, 3, 3), mode=1, pad_mode='pad',
                  pad=(1, 3, 4.2, 5, 6, 1), stride=1, dilation=1, group=1, data_format='NCDHW')


'''
TEST_SUMMARY:test operator conv3d with mode is 3, -2
'''


@pytest.mark.parametrize("mode", [3, -2])
def test_conv3d_mode_value_3_neg(mode):
    fact = Conv3dFactory(input_shape=(32, 16, 10, 32, 32), out_channel=3, kernal_size=(4, 6, 2),
                         mode=mode)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3d with mode is tuple, list, str, float
mode should be an int
'''


@pytest.mark.parametrize("mode", [(1, 2, 3), [1, 2, 3], "qqq", 1.0])
def test_conv3d_mode_type_error(mode):
    fact = Conv3dFactory(input_shape=(32, 16, 10, 32, 32), out_channel=3, kernal_size=(4, 6, 2),
                         mode=mode)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3d with input shape is 4d
input shape should be 5d
'''


def test_conv3d_input_4d():
    with pytest.raises(ValueError):
        Conv3dFactory(input_shape=(32, 16, 10, 32), out_channel=3, kernal_size=(4, 6, 2))


'''
TEST_SUMMARY:test operator conv3d with input shape is 6d
'''


def test_conv3d_input_6d():
    with pytest.raises(ValueError):
        Conv3dFactory(input_shape=(32, 16, 10, 32, 32, 12), out_channel=3,
                      kernal_size=(4, 6, 2))


'''
TEST_SUMMARY:test operator conv3d with out_channel is type error
'''


@pytest.mark.parametrize("out_channel", ["qqq", 2.0, (1, 2, 3), [2, 4, 6]])
def test_conv3d_out_channel_type_not_int(out_channel):
    with pytest.raises(TypeError):
        Conv3dFactory(input_shape=(32, 16, 10, 32, 32), out_channel=out_channel,
                      kernal_size=(4, 6, 2))


'''
TEST_SUMMARY:test operator conv3d with kernal_size type is list
'''


def test_conv3d_kernal_size_list():
    fact = Conv3dFactory(input_shape=(32, 16, 10, 32, 32),
                         out_channel=3, kernal_size=[2, 4, 6])
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3d with pad is type error
 `pad` should be one of ['int', 'tuple']
'''


@pytest.mark.parametrize("pad", ["qqq", [2, 4, 6]])
def test_conv3d_pad_type_str_list(pad):
    fact = Conv3dFactory(input_shape=(32, 16, 10, 32, 32),
                         out_channel=3, kernal_size=(3, 4, 5), pad=pad)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3d with stride is strt, float, list
 `stride` should be one of ['int', 'tuple'],
'''


@pytest.mark.parametrize("stride", ["qqq", 2.0, [2, 4, 6]])
def test_conv3d_stride_type_strt_float_list(stride):
    fact = Conv3dFactory(input_shape=(32, 16, 10, 32, 32),
                         out_channel=3, kernal_size=(3, 4, 5), stride=stride)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3d with stride is value error
'stride' should be an positive int number or a tuple of three positive int numbers
'''


@pytest.mark.parametrize("stride", [-3, (2, 3), (2, 3, 4, 5), (1, 2, 3, 4, 5, 3)])
def test_conv3d_stride_value_neg_int(stride):
    fact = Conv3dFactory(input_shape=(32, 16, 10, 32, 32),
                         out_channel=3, kernal_size=(3, 4, 5), stride=stride)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3d with dilation is type error
`dilation` should be one of ['int', 'tuple']
'''


@pytest.mark.parametrize("dilation", ["qqq", 2.0, [2, 4, 6]])
def test_conv3d_dilation_type_str_sloat_list(dilation):
    fact = Conv3dFactory(input_shape=(32, 16, 10, 32, 32),
                         out_channel=3, kernal_size=(3, 4, 5), dilation=dilation)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3d with dilation is neg
'dilation' should be an positive int number or a tuple of three positive int numbers
'''


@pytest.mark.parametrize("dilation", [-3, (2, 1), (1, 2, 3, 4), (1, 2, 3, 4, 2, 1)])
def test_conv3d_dilation_value_neg(dilation):
    fact = Conv3dFactory(input_shape=(32, 16, 10, 32, 32),
                         out_channel=3, kernal_size=(3, 4, 5), dilation=dilation)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3d with group is type error
`group` in `Conv3D` should be an int and must > 0,
'''


@pytest.mark.parametrize("group", ["qqq", 2.0, [2, 4, 6], (1, 2, 3)])
def test_conv3d_group_type_str_float_list_tuple(group):
    with pytest.raises(TypeError):
        Conv3dnet(out_channel=32, kernel_size=(4, 3, 3), group=group)


'''
TEST_SUMMARY:test operator conv3d with group is neg
'''


def test_conv3d_group_value_neg():
    with pytest.raises(ValueError):
        Conv3dFactory(input_shape=(32, 16, 10, 32, 32), out_channel=4, kernal_size=(3, 4, 5),
                      group=-2)


'''
TEST_SUMMARY:test operator conv3d with data_format is not 'NCDHW'
'''


@pytest.mark.parametrize("data_format", ["NDHWC", "NCHW"])
def test_conv3d_data_format_value_not_ncdhw(data_format):
    fact = Conv3dFactory(input_shape=(32, 16, 10, 32, 32),
                         out_channel=3, kernal_size=(3, 4, 5),
                         data_format=data_format)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3d with input dtype is error
`x` should be subclass of Tensor[Float16], Tensor[Float32]
'''


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, np.uint64, np.int16, np.bool_])
def test_conv3d_input_dtype_not_fp32_fp16(dtype):
    fact = Conv3dFactory(input_shape=(32, 16, 10, 32, 32), out_channel=3,
                         kernal_size=(4, 6, 2), dtype=dtype)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3d with input dtypenot same as weight type
type of `w` should be same as `x
'''


def test_conv3d_input_dtype_not_same_as_weight():
    fact = Conv3dFactory(input_shape=(32, 16, 10, 32, 32), out_channel=3,
                         kernal_size=(4, 6, 2), dtype=np.float16, weight_dtype=np.float32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3d with input is not tensor
'''


@pytest.mark.parametrize("x", [2, 3.2, [1.0, 3.0, 5.0], "test"])
def test_conv3d_input_not_tensor(x):
    input_x = x
    weight_np = np.random.randn(16, 33, 8, 6, 7).astype(np.float16)
    net = Conv3dnet(out_channel=33, kernel_size=(8, 6, 7))
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(input_x, Tensor(weight_np))


'''
TEST_SUMMARY:test operator conv3d with weight is not tensor
'''


@pytest.mark.parametrize("weight", [2, 3.2, [1.0, 3.0, 5.0], "test"])
def test_conv3d_weight_not_tensor(weight):
    input_x = np.random.randn(32, 16, 10, 32, 32).astype(np.float16)
    weight_np = weight
    net = Conv3dnet(out_channel=33, kernel_size=(8, 6, 7))
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(Tensor(input_x), weight_np)


'''
TEST_SUMMARY:test operator conv3d with weight dtype is not fp32, fp16
weight should be subclass of Tensor[Float16]
'''


@pytest.mark.parametrize("weight", [np.int32, np.int64, np.uint32, np.uint64, np.int16, np.bool_])
def test_conv3d_weight_dtype_not_fp32_fp16(weight):
    fact = Conv3dFactory(input_shape=(32, 16, 10, 32, 32), out_channel=3,
                         kernal_size=(4, 6, 2), weight_dtype=weight)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3d with weight is not 4d,6d,or kernel_size not equal to w_shape[1:4]
`weight rank` in `Conv3D` should be an int and must == 5
the `kernel_size` should be == w_shape[1:4]
'''


def test_conv3d_weight_4d_6d_kernel_size_not_equal_w_shape_1_4():
    input_np = np.random.randn(3, 16, 5, 7, 8).astype(np.float16)
    weight_np = np.random.randn(33, 16, 8, 8).astype(np.float16)
    net_ms = Conv3dnet(out_channel=3, kernel_size=(8, 8, 8))
    fact = AnyNetFactory(net_ms)
    with pytest.raises(ValueError):
        fact(Tensor(input_np), Tensor(weight_np))

    input_np = np.random.randn(3, 16, 5, 7, 8).astype(np.float16)
    weight_np = np.random.randn(33, 16, 8, 8, 8, 8).astype(np.float16)
    net_ms = Conv3dnet(out_channel=3, kernel_size=(8, 8, 8))
    fact = AnyNetFactory(net_ms)
    with pytest.raises(ValueError):
        fact(Tensor(input_np), Tensor(weight_np))

    input_np = np.random.randn(3, 16, 5, 7, 8).astype(np.float16)
    weight_np = np.random.randn(33, 16, 8, 3, 8).astype(np.float16)
    net_ms = Conv3dnet(out_channel=33, kernel_size=(8, 8, 8))
    fact = AnyNetFactory(net_ms)
    with pytest.raises(ValueError):
        fact(Tensor(input_np), Tensor(weight_np))
