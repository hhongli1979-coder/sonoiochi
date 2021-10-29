from ..share.ops.primitive import Conv3DTransposeFactory
from ..share.meta import AnyNetFactory
from ..share.ops.primitive.conv3dtranspose_ops import Conv3DTransposeNet
from ..share.utils import allclose_nparray
from mindspore import Tensor
import numpy as np
import pytest
import torch
import mindspore.common.dtype as mstype

'''
TEST_SUMMARY:test operator conv3dtranspose with input shape 1x64x16x50
'''


def test_conv3dtranspose_input_32x16x10x32x32():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 2), dtype=np.float32, weight_dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3dtranspose with stride is tuple
'''


def test_conv3dtranspose_stride_tuple():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(3, 5, 4), pad_mode='valid', stride=(2, 4, 3),
                                  data_format="NCDHW", dtype=np.float32, weight_dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3dtranspose with stride is int
'''


def test_conv3dtranspose_stride_int():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 4), pad_mode='same', stride=4,
                                  data_format="NCDHW")
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3dtranspose with dilation is tuple
'''


def test_conv3dtranspose_dilation_tuple():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 2), pad_mode='valid', dilation=(1, 4, 9))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3dtranspose with dilation is int
dilation in D dimension only supports 1.
'''


def test_conv3dtranspose_dilation_int():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 2), pad_mode='same', dilation=(1, 4, 4))

    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3dtranspose with output_padding is tuple
'''


def test_conv3dtranspose_output_padding_tuple():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 2), pad_mode='pad', stride=(6, 5, 8),
                                  output_padding=(5, 4, 3))

    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3dtranspose with output_padding is int
'''


def test_conv3dtranspose_output_padding_int():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 5), pad_mode='pad', stride=4,
                                  output_padding=2)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3dtranspose with kernel_size is int
'''


def test_conv3dtranspose_kernel_size_int():
    dout_np = np.random.randn(3, 16, 5, 7, 8).astype(np.float16)
    weight_np = np.random.randn(16, 8, 5, 5, 5).astype(np.float16)
    net_ms = Conv3DTransposeNet(in_channel=16, out_channel=8, kernel_size=5, pad_mode='valid')
    fact = AnyNetFactory(net_ms)
    out = fact(Tensor(dout_np), Tensor(weight_np))

    net_torch = torch.nn.ConvTranspose3d(in_channels=16, out_channels=8, kernel_size=5, bias=False)
    net_torch.register_parameter('weight',
                                 torch.nn.Parameter(torch.tensor(weight_np.astype(np.float32))))
    inputs = torch.tensor(dout_np.astype(np.float32))
    fact_torch = net_torch(inputs)

    allclose_nparray(fact_torch.detach().numpy(), out.asnumpy(), 0.001, 0.001)


'''
TEST_SUMMARY:test operator conv3dtranspose with pad is int and output_padding is tuple
'''


def test_conv3dtranspose_pad_int_output_padding_tuple():
    fact = Conv3DTransposeFactory(dout_shape=(3, 16, 5, 7, 8), in_channel=16, out_channel=4,
                                  kernel_size=(5, 6, 7), pad_mode='pad', stride=(3, 4, 5), pad=4,
                                  output_padding=(2, 3, 4))

    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3dtranspose with pad is six int in tuple
'''


def test_conv3dtranspose_pad_int_six_diff():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 64, 32), in_channel=16, out_channel=4,
                                  kernel_size=(5, 8, 7), pad=(3, 4, 5, 1, 2, 4))

    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3dtranspose with pad is 6d
'''


def test_conv3dtranspose_pad_6d():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 5), pad=(2, 3, 4))

    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3dtranspose with pad is int
'''


def test_conv3dtranspose_kernel_size_greater_input():
    fact = Conv3DTransposeFactory(dout_shape=(2, 4, 3, 2, 2), in_channel=4, out_channel=4,
                                  kernel_size=(5, 6, 7), pad_mode='valid')

    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3dtranspose with input and parameters are not defualt
'''


def test_conv3dtranspose_pad_mode_group_dilation_not_default():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=8,
                                  kernel_size=(4, 4, 4), pad_mode='same', dilation=(1, 4, 3),
                                  group=1)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3dtranspose with input and parameters are not defualt
'''


def test_conv3dtranspose_input_and_params_not_defualt():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 4, 4), pad=2, dilation=(1, 4, 3), stride=4,
                                  output_padding=(1, 3, 2))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3dtranspose with group is int
'''


def test_conv3dtranspose_all_param_int():
    dout_np = np.random.randn(3, 16, 5, 7, 8).astype(np.float16)
    weight_np = np.random.randn(16, 8, 3, 3, 3).astype(np.float16)
    net_ms = Conv3DTransposeNet(in_channel=16, out_channel=8, kernel_size=3, mode=1,
                                pad_mode='pad', pad=2, stride=2, dilation=1, group=1,
                                output_padding=1, data_format="NCDHW")
    fact = AnyNetFactory(net_ms)
    out = fact(Tensor(dout_np), Tensor(weight_np))

    net_torch = torch.nn.ConvTranspose3d(in_channels=16, out_channels=8, kernel_size=3, padding=2,
                                         stride=2, dilation=1, groups=1, output_padding=1,
                                         bias=False)
    net_torch.register_parameter('weight',
                                 torch.nn.Parameter(torch.tensor(weight_np.astype(np.float32))))
    inputs = torch.tensor(dout_np.astype(np.float32))
    fact_torch = net_torch(inputs)

    allclose_nparray(fact_torch.detach().numpy(), out.asnumpy(), 0.001, 0.001)


'''
TEST_SUMMARY:test operator conv3dtranspose with parameters is defualt
'''


def test_conv3dtranspose_paramters_defualt():
    dout_np = np.random.randn(3, 16, 8, 6, 12).astype(np.float16)
    weight_np = np.random.randn(16, 8, 3, 5, 4).astype(np.float16)
    net_ms = Conv3DTransposeNet(in_channel=16, out_channel=8, kernel_size=(3, 5, 4),
                                pad_mode='valid')
    net_ms_d = Conv3DTransposeNet(in_channel=16, out_channel=8, kernel_size=(3, 5, 4),
                                  pad_mode='valid', mode=1, pad=0, stride=1, dilation=1, group=1,
                                  output_padding=0, data_format='NCDHW')
    fact = AnyNetFactory(net_ms)
    out = fact(Tensor(dout_np), Tensor(weight_np))
    fact1 = AnyNetFactory(net_ms_d)
    out1 = fact1(Tensor(dout_np), Tensor(weight_np))

    allclose_nparray(out1.asnumpy(), out.asnumpy(), 0.001, 0.001)


'''
TEST_SUMMARY:test operator conv3dtranspose with stride is int
the [stride's H*W] must in range [[1,256]]
the [stride's H*W*D] must in range [[1,343]]
'''


def test_conv3dtranspose_stride_greater():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 2), pad_mode='same', stride=10,
                                  data_format="NCDHW")
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with stride is int for gpu
'''


# 忽略 Ascend 环境
def test_conv3dtranspose_stride_greater_for_gpu():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 2), pad_mode='same', stride=10,
                                  data_format="NCDHW")
    fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with kernel_size is not in range
the [filter H*W*D] must in range [[1,343]]
'''


def test_conv3dtranspose_kernel_size_not_in_range():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(8, 8, 8))
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with kernel_size not 3d
'''


@pytest.mark.parametrize("kernel_size", [(8, 8), (5, 7, 3, 1), (3, 6, 3, 6, 8)])
def test_conv3dtranspose_kernel_size_not_three(kernel_size):
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        Conv3DTransposeNet(in_channel=16, out_channel=33, kernel_size=kernel_size)


'''
TEST_SUMMARY:test operator conv3dtranspose with pad is not 6d
'''


def test_conv3dtranspose_pad_not_6d():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 2), pad_mode='pad', pad=(2, 3, 4, 5))
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with mode is value error
'''


@pytest.mark.parametrize("mode", [3, -2])
def test_conv3dtranspose_mode_value_error(mode):
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 2), mode=mode)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with mode is type error
'''


@pytest.mark.parametrize("mode", [(1, 2, 3), [1, 2, 3], "qqq", 1.0])
def test_conv3dtranspose_mode_type_error(mode):
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 2), mode=mode)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with input shape is 1d
'''


def test_conv3dtranspose_input_1d():
    fact = Conv3DTransposeFactory(dout_shape=(32,), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 2))
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with input shape is 4d
'''


def test_conv3dtranspose_input_4d():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 2))
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with input shape is 6d
'''


def test_conv3dtranspose_input_6d():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32, 12), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 2))
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with output_padding is range max(stride, dilation)
'''


def test_conv3dtranspose_stride_less_output_padding():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 2), stride=(6, 5, 8), dilation=(1, 3, 8),
                                  output_padding=(6, 3, 7))
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with kernel_size + dilation > input_shape
Input is too large, the minimum tiling may exceed L1_Buffer
'''


def test_conv3dtranspose_dilation_and_kernel_size_greater_input():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 2), stride=(6, 5, 8), dilation=(1, 6, 8))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3dtranspose with kernel_size + dilation > input_shape for gpu
'''


# 忽略 Ascend 环境
def test_conv3dtranspose_dilation_and_kernel_size_greater_input_for_gpu():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 2), stride=(6, 5, 8), dilation=(1, 6, 8))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator conv3dtranspose with in_channel is type error
'''


@pytest.mark.parametrize("in_channel", ["qqq", 2.0, (1, 2, 3), [2, 4, 6]])
def test_conv3dtranspose_in_channel_type_error(in_channel):
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=in_channel,
                                      out_channel=3, kernel_size=(4, 6, 2))
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with out_channel is type error
'''


@pytest.mark.parametrize("out_channel", ["qqq", 2.0, (1, 2, 3), [2, 4, 6]])
def test_conv3dtranspose_out_channel_type_error(out_channel):
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16,
                                      out_channel=out_channel, kernel_size=(4, 6, 2))
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with kernel_size is type error
'''


@pytest.mark.parametrize("kernel_size", ["qqq", 2.0, [2, 4, 6]])
def test_conv3dtranspose_kernel_size_type_error(kernel_size):
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16,
                                      out_channel=3, kernel_size=kernel_size)
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with pad is type error
'''


@pytest.mark.parametrize("pad_mode", [[1, 2, 3], (2, 4, 6), 5, -6])
def test_conv3dtranspose_pad_mode_type_error(pad_mode):
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16,
                                  out_channel=3, kernel_size=(3, 4, 5), pad_mode=pad_mode)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with pad is type error
'''


def test_conv3dtranspose_pad_mode_value_error():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16,
                                  out_channel=3, kernel_size=(3, 4, 5), pad_mode="qqq")
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with pad is type error
'''


@pytest.mark.parametrize("pad", ["qqq", [2, 4, 6]])
def test_conv3dtranspose_pad_type_error(pad):
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16,
                                  out_channel=3, kernel_size=(3, 4, 5), pad=pad)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with pad is value error
'''


@pytest.mark.parametrize("pad", [-7, (8, 8), (5, 7, 3, 1), (3, 6, 3, 6, 8)])
def test_conv3dtranspose_pad_value_error(pad):
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16,
                                  out_channel=3, kernel_size=(3, 4, 5), pad=pad)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with stride is type error
'''


@pytest.mark.parametrize("stride", ["qqq", 2.0, [2, 4, 6]])
def test_conv3dtranspose_stride_type_error(stride):
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16,
                                  out_channel=3, kernel_size=(3, 4, 5), stride=stride)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with stride is value error
'''


@pytest.mark.parametrize("stride", [-3, (2, 3), (4, 7, 2, 6), (3, 6, 3, 6, 8), (4, 7, 2, 6, 4, 6)])
def test_conv3dtranspose_stride_value_error(stride):
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16,
                                  out_channel=3, kernel_size=(3, 4, 5), stride=stride)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with dilation is type error
'''


@pytest.mark.parametrize("dilation", ["qqq", 2.0, [2, 4, 6]])
def test_conv3dtranspose_dilation_type_error(dilation):
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16,
                                  out_channel=3, kernel_size=(3, 4, 5), dilation=dilation)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with dilation is value error
'''


@pytest.mark.parametrize("dilation",
                         [-3, (2, 3), (4, 7, 2, 6), (4, 7, 2, 6, 3, 6), (3, 6, 3, 6, 8)])
def test_conv3dtranspose_dilation_value_error(dilation):
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16,
                                  out_channel=3, kernel_size=(3, 4, 5), dilation=dilation)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with dilation D is not one
'''


def test_conv3dtranspose_dilation_d_int():
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        Conv3DTransposeNet(in_channel=16, out_channel=8, kernel_size=(3, 4, 5), dilation=3)

    with pytest.raises((RuntimeError, TypeError, ValueError)):
        Conv3DTransposeNet(in_channel=16, out_channel=8, kernel_size=(3, 4, 5),
                           dilation=(2, 3, 4))


'''
TEST_SUMMARY:test operator conv3dtranspose with group is type error
'''


@pytest.mark.parametrize("group", ["qqq", 2.0, [2, 4, 6], (1, 2, 3)])
def test_conv3dtranspose_group_type_error(group):
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        Conv3DTransposeNet(in_channel=16, out_channel=8, kernel_size=5, group=group)


'''
TEST_SUMMARY:test operator conv3dtranspose with group is value error
'''


@pytest.mark.parametrize("group", [-2, 0, 2])
def test_conv3dtranspose_group_value_error(group):
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        Conv3DTransposeNet(in_channel=16, out_channel=8, kernel_size=5, group=group)


'''
TEST_SUMMARY:test operator conv3dtranspose with output_padding is type error
'''


@pytest.mark.parametrize("output_padding", ["qqq", 2.0, [2, 4, 6]])
def test_conv3dtranspose_output_padding_type_error(output_padding):
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16,
                                  out_channel=3, kernel_size=(3, 4, 5),
                                  output_padding=output_padding)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with output_padding is value error
'''


@pytest.mark.parametrize("output_padding",
                         [("1", "2"), -4, (2, 3), (8, 5, 3, 8), (4, 7, 2, 6, 4, 6),
                          (3, 6, 3, 6, 8)])
def test_conv3dtranspose_output_padding_value_error(output_padding):
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16,
                                  out_channel=3, kernel_size=(3, 4, 5),
                                  output_padding=output_padding)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with data_format is value error
'''


@pytest.mark.parametrize("data_format", [2, 2.0, [2, 4, 6], "HKFJS"])
def test_conv3dtranspose_data_format_value_error(data_format):
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16,
                                  out_channel=3, kernel_size=(3, 4, 5),
                                  data_format=data_format)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with in channel is value error
'''


def test_conv3dtranspose_in_channel_value_error():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=10, out_channel=3,
                                  kernel_size=(4, 6, 2))
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with dtype is error
'''


@pytest.mark.parametrize("dtype",
                         [np.int32, np.int64, np.uint32, np.uint64, np.int16, np.bool_])
def test_conv3dtranspose_input_dtype_error(dtype):
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 2), dtype=dtype)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator conv3dtranspose with dout is scalar tensor
'''


def test_conv3dtranspose_dout_error_scalar_tensor():
    dout = Tensor(2.0, mstype.float16)
    weight_np = np.random.randn(16, 33, 8, 6, 7).astype(np.float16)
    net = Conv3DTransposeNet(in_channel=16, out_channel=33, kernel_size=(8, 6, 7))
    fact = AnyNetFactory(net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(dout, Tensor(weight_np))


'''
TEST_SUMMARY:test operator conv3dtranspose with weight is scalar tensor
'''


def test_conv3dtranspose_weight_error_scalar_tensor():
    dout = Tensor(np.random.randn(16, 33, 8, 6, 7).astype(np.float16))
    weight_np = Tensor(2.0, mstype.float16)
    net = Conv3DTransposeNet(in_channel=16, out_channel=33, kernel_size=(8, 6, 7))
    fact = AnyNetFactory(net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(dout, weight_np)


'''
TEST_SUMMARY:test operator conv3dtranspose with dout is int
'''


def test_conv3dtranspose_dout_error_int():
    dout = 2
    weight_np = np.random.randn(16, 33, 8, 6, 7).astype(np.float16)
    net = Conv3DTransposeNet(in_channel=16, out_channel=33, kernel_size=(8, 6, 7))
    fact = AnyNetFactory(net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(dout, Tensor(weight_np))


'''
TEST_SUMMARY:test operator conv3dtranspose with dout is float
'''


def test_conv3dtranspose_dout_error_float():
    dout = 2.0
    weight_np = np.random.randn(16, 33, 8, 6, 7).astype(np.float16)
    net = Conv3DTransposeNet(in_channel=16, out_channel=33, kernel_size=(8, 6, 7))
    fact = AnyNetFactory(net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(dout, Tensor(weight_np))


'''
TEST_SUMMARY:test operator conv3dtranspose with dout is list
'''


def test_conv3dtranspose_dout_error_list():
    dout = [1.0, 3.0, 5.0]
    weight_np = np.random.randn(16, 33, 8, 6, 7).astype(np.float16)
    net = Conv3DTransposeNet(in_channel=16, out_channel=33, kernel_size=(8, 6, 7))
    fact = AnyNetFactory(net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(dout, Tensor(weight_np))


'''
TEST_SUMMARY:test operator conv3dtranspose with dout is str
'''


def test_conv3dtranspose_dout_error_str():
    dout = "qqqq"
    weight_np = np.random.randn(16, 33, 8, 6, 7).astype(np.float16)
    net = Conv3DTransposeNet(in_channel=16, out_channel=33, kernel_size=(8, 6, 7))
    fact = AnyNetFactory(net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(dout, Tensor(weight_np))


'''
TEST_SUMMARY:test operator conv3dtranspose with weight is int
'''


def test_conv3dtranspose_weight_error_int():
    dout = np.random.randn(32, 16, 10, 32, 32).astype(np.float16)
    weight_np = 2
    net = Conv3DTransposeNet(in_channel=16, out_channel=33, kernel_size=(8, 6, 7))
    fact = AnyNetFactory(net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(Tensor(dout), weight_np)


'''
TEST_SUMMARY:test operator conv3dtranspose with weight is float
'''


def test_conv3dtranspose_weight_error_float():
    dout = np.random.randn(32, 16, 10, 32, 32).astype(np.float16)
    weight_np = 2.0
    net = Conv3DTransposeNet(in_channel=16, out_channel=33, kernel_size=(8, 6, 7))
    fact = AnyNetFactory(net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(Tensor(dout), weight_np)


'''
TEST_SUMMARY:test operator conv3dtranspose with weight is list
'''


def test_conv3dtranspose_weight_error_list():
    dout = np.random.randn(32, 16, 10, 32, 32).astype(np.float16)
    weight_np = [1.0, 4.0, 5.0]
    net = Conv3DTransposeNet(in_channel=16, out_channel=33, kernel_size=(8, 6, 7))
    fact = AnyNetFactory(net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(Tensor(dout), weight_np)


'''
TEST_SUMMARY:test operator conv3dtranspose with weight is str
'''


def test_conv3dtranspose_weight_error_str():
    dout = np.random.randn(32, 16, 10, 32, 32).astype(np.float16)
    weight_np = "qqqq"
    net = Conv3DTransposeNet(in_channel=16, out_channel=33, kernel_size=(8, 6, 7))
    fact = AnyNetFactory(net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(Tensor(dout), weight_np)


'''
TEST_SUMMARY:test operator conv3dtranspose with pad_mode is same pad is not zero
'''


def test_conv3dtranspose_pad_mode_same_pad_not_defualt():
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        Conv3DTransposeNet(in_channel=16, out_channel=8, kernel_size=3, pad_mode='same',
                           pad=3)


'''
TEST_SUMMARY:test operator conv3dtranspose with pad_mode is same output_padding is not zero
'''


def test_conv3dtranspose_pad_mode_same_output_padding_not_defualt():
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        Conv3DTransposeNet(in_channel=16, out_channel=8, kernel_size=3, pad_mode='same',
                           output_padding=3)


'''
TEST_SUMMARY:test operator conv3dtranspose with pad_mode is valid pad is not zero
'''


def test_conv3dtranspose_pad_mode_valid_pad_not_defualt():
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        Conv3DTransposeNet(in_channel=16, out_channel=8, kernel_size=3, pad_mode='valid',
                           pad=3)


'''
TEST_SUMMARY:test operator conv3dtranspose with pad_mode is valid output_padding is not zero
'''


def test_conv3dtranspose_pad_mode_valid_output_padding_not_defualt():
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        Conv3DTransposeNet(in_channel=16, out_channel=8, kernel_size=3, pad_mode='valid',
                           output_padding=3)
