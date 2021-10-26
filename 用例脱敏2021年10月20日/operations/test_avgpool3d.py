from ..share.ops.primitive import AvgPool3DMock
from ..share.ops.primitive.avgpool3d_ops import AvgPool3D
from mindspore import Tensor
import numpy as np
import pytest
from ..share.meta import AnyNetFactory

'''
TEST_SUMMARY:avgpool3d 算子测试, input 5d,ksize 1, strides 1, pad_mode is valid,
divisor_override is 2, fp16
'''


def test_avgpool3d_2x3x7x8x9_ksize_1_strides_1_pad_mode_valid_divisor_override_2_valid_fp16():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16))
    fact = AvgPool3DMock(attributes={'kernel_size': 1, "strides": 1, "pad_mode": "valid", "pad": 0,
                                     "ceil_mode": False, "count_include_pad": True,
                                     "divisor_override": 2, "data_format": "NCDHW"},
                         inputs=[x])
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: avgpool3d 算子测试, ksize 2, strides 4, pad_mode is same,fp32
'''


def test_avgpool3d_ksize_2_strides_4_pad_mode_same_fp32():
    x = Tensor(np.random.randn(12, 8, 6, 18, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': 3, "strides": 1, "pad_mode": "same", "pad": 0,
                    "ceil_mode": False, "count_include_pad": True,
                    "divisor_override": 0, "data_format": "NCDHW"},
        inputs=[x])
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: avgpool3d 算子测试, ksize 2, strides 4, pad_mode is same,pad=(0,0,0,0,0,0),fp16
'''


def test_avgpool3d_ksize_2_strides_4_pad_mode_same_pad_tuple_ceil_mode_true_fp16():
    np.random.seed(3)
    x = Tensor(np.random.randn(12, 8, 9, 8, 10).astype(np.float16))
    fact = AvgPool3DMock(
        attributes={'kernel_size': 2, "strides": 4, "pad_mode": "same", "pad": (0, 0, 0, 0, 0, 0),
                    "ceil_mode": True, "count_include_pad": True,
                    "divisor_override": 3, "data_format": "NCDHW"},
        inputs=[x])
    fact.forward_mindspore_impl()
    fact.grad_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试,divisor_override is 0
'''


def test_avgpool3d_divisor_override_0_fp16():
    x = Tensor(np.random.randn(12, 8, 9, 8, 10).astype(np.float16))
    fact = AvgPool3DMock(
        attributes={'kernel_size': 2, "strides": 4, "pad_mode": "pad", "pad": 0,
                    "ceil_mode": False, "count_include_pad": True,
                    "divisor_override": 0, "data_format": "NCDHW"},
        inputs=[x])
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:avgpool3d 算子测试, ksize is 5, stride is (1, 1, 2),pad_mode is pad, pad=2 ,fp32
'''


def test_avgpool3d_ksize_5_stride_1x1x2_pad_mode_pad_pad_2_fp32():
    x = Tensor(np.random.randn(12, 8, 9, 8, 10).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': 5, "strides": (1, 1, 2), "pad_mode": "pad", "pad": 2,
                    "ceil_mode": False, "count_include_pad": True,
                    "divisor_override": 2, "data_format": "NCDHW"},
        inputs=[x])
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:avgpool3d 算子测试, ksize is 15, strides (1, 1, 2),pad_mode is pad
pad=(2,3,4,5,6,1),fp32
'''


def test_avgpool3d_ksize_15_stride_1x1x2_pad_mode_pad_pad_2x3x4x5x6x1_fp32():
    x = Tensor(np.random.randn(12, 8, 9, 8, 10).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': 6, "strides": 6, "pad_mode": "pad", "pad": (2, 3, 4, 5, 5, 1),
                    "ceil_mode": False, "count_include_pad": True,
                    "divisor_override": 2, "data_format": "NCDHW"},
        inputs=[x])
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:avgpool3d 算子测试, ksize is 5, stride is (1, 1, 2),pad_mode is pad, pad=0 ,fp16
'''


def test_avgpool3d_ksize_5_stride_3x3x3_pad_mode_pad_pad_0_cel_mode_true_fp16():
    x = Tensor(np.random.randn(12, 8, 9, 8, 10).astype(np.float16))
    fact = AvgPool3DMock(
        attributes={'kernel_size': 5, "strides": (3, 3, 3), "pad_mode": "pad", "pad": 0,
                    "ceil_mode": True, "count_include_pad": True,
                    "divisor_override": 8, "data_format": "NCDHW"},
        inputs=[x])
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:avgpool3d 算子测试, input 5d,ksize 1, strides 1, pad_mode is valid,
count_include_pad is False, divisor_override is 2, fp16
'''


def test_avgpool3d_2x3x7x8x9_ceil_mode_true_count_include_pad_false_fp16():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16))
    fact = AvgPool3DMock(attributes={'kernel_size': 3, "strides": 1, "pad_mode": "valid", "pad": 0,
                                     "ceil_mode": True, "count_include_pad": False,
                                     "divisor_override": 0, "data_format": "NCDHW"},
                         inputs=[x])
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:avgpool3d 算子测试, pad_mode is valid, and pad is tuple
'''


def test_avgpool3d_0x0x0x0x0x0_pad_mode_valid_pad_tuple_fp16():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16))
    fact = AvgPool3DMock(
        attributes={'kernel_size': 1, "strides": 1, "pad_mode": "valid", "pad": (0, 0, 0, 0, 0, 0),
                    "ceil_mode": False, "count_include_pad": False,
                    "divisor_override": 2, "data_format": "NCDHW"},
        inputs=[x])
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: avgpool3d 算子测试,ksize tuple (5, 6, 7), strides int 6, fp16
'''


def test_avgpool3d_ksize_tuple_strides_6_fp16():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16))
    fact = AvgPool3DMock(
        attributes={'kernel_size': (5, 6, 7), "strides": 6, "pad_mode": "valid", "pad": 0,
                    "data_format": "NCDHW"},
        inputs=[x])
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: avgpool3d 算子测试, ksize tuple, strides tuple, fp32
'''


def test_avgpool3d_ksize_tuple_strides_tuple_fp32():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': (5, 6, 7), "strides": (5, 7, 8), "pad_mode": "valid", "pad": 0,
                    "data_format": "NCDHW"},
        inputs=[x])
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: avgpool3d 算子测试, ksize 0
'kernel_size' should be an positive int number or a tuple of three positive int numbers
'''


def test_avgpool3d_ksize_0():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': 0, "strides": (5, 7, 8), "pad_mode": "valid", "pad": 0,
                    "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试, ksize -1
'kernel_size' should be an positive int number or a tuple of three positive int numbers
'''


def test_avgpool3d_ksize_neg():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': -1, "strides": (5, 7, 8), "pad_mode": "valid", "pad": 0,
                    "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试, ksize tuple and len is 2
'kernel_size' should be an positive int number or a tuple of three positive int numbers
'''


def test_avgpool3d_ksize_tuple_len_2_fp32():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': (5, 6), "strides": (5, 7, 8), "pad_mode": "valid", "pad": 0,
                    "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试, ksize tuple and len is 4
kernel_size should be an positive int number or a tuple of three positive int numbers
'''


def test_avgpool3d_ksize_tuple_len_4_fp32():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': (5, 6, 7, 8), "strides": (5, 7, 8), "pad_mode": "valid",
                    "pad": 0,
                    "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试, ksize float
the type of `kernel_size` should be one of ['int', 'tuple']
'''


def test_avgpool3d_ksize_float_fp32():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': 3.2, "strides": (5, 7, 8), "pad_mode": "valid", "pad": 0,
                    "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试, ksize list
the type of `kernel_size` should be one of ['int', 'tuple']
'''


def test_avgpool3d_ksize_list_fp32():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': [1, 2, 3], "strides": (5, 7, 8), "pad_mode": "valid", "pad": 0,
                    "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试, ksize tuple and dtype is str
'''


def test_avgpool3d_ksize_tuple_str_fp32():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': ('a', 'b', 'c'), "strides": (5, 7, 8), "pad_mode": "valid",
                    "pad": 0,
                    "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试, ksize tuple and dtype is float
'''


def test_avgpool3d_ksize_tuple_float_fp32():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': (3.2, 2.5, 3.3), "strides": (5, 7, 8), "pad_mode": "valid",
                    "pad": 0,
                    "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:avgpool3d 算子测试, strides is 0
'strides' should be an positive int number or a tuple of three positive int numbers
'''


def test_avgpool3d_strides_0():
    x = Tensor(np.random.randn(12, 8, 9, 8, 10).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': 5, "strides": 0, "pad_mode": "pad", "pad": 2,
                    "ceil_mode": False, "count_include_pad": True,
                    "divisor_override": 2, "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:avgpool3d 算子测试, strides is tuple and len is 2
'strides' should be an positive int number or a tuple of three positive int numbers
'''


def test_avgpool3d_strides_len_2():
    x = Tensor(np.random.randn(12, 8, 9, 8, 10).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': 5, "strides": (2, 1), "pad_mode": "pad", "pad": 2,
                    "ceil_mode": False, "count_include_pad": True,
                    "divisor_override": 2, "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:avgpool3d 算子测试, strides is tuple and len is 4
'strides' should be an positive int number or a tuple of three positive int numbers
'''


def test_avgpool3d_strides_len_4():
    x = Tensor(np.random.randn(12, 8, 9, 8, 10).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': 5, "strides": (2, 3, 4, 1), "pad_mode": "pad", "pad": 2,
                    "ceil_mode": False, "count_include_pad": True,
                    "divisor_override": 2, "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:avgpool3d 算子测试, strides is float
the type of `strides` should be one of ['int', 'tuple']
'''


def test_avgpool3d_strides_float():
    x = Tensor(np.random.randn(12, 8, 9, 8, 10).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': 5, "strides": 3.54, "pad_mode": "pad", "pad": 2,
                    "ceil_mode": False, "count_include_pad": True,
                    "divisor_override": 2, "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:avgpool3d 算子测试, strides is list
the type of `strides` should be one of ['int', 'tuple']
'''


def test_avgpool3d_strides_list():
    x = Tensor(np.random.randn(12, 8, 9, 8, 10).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': 5, "strides": [3, 2, 3], "pad_mode": "pad", "pad": 2,
                    "ceil_mode": False, "count_include_pad": True,
                    "divisor_override": 2, "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:avgpool3d 算子测试, strides is tuple and dtype is float
'''


def test_avgpool3d_strides_tuple_float():
    x = Tensor(np.random.randn(12, 8, 9, 8, 10).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': 5, "strides": (3.6, 2.3, 3.1), "pad_mode": "pad", "pad": 2,
                    "ceil_mode": False, "count_include_pad": True,
                    "divisor_override": 2, "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试, pad_mode is "test"
the `pad_mode` should be str and must be in `['VALID', 'SAME', 'PAD']`
'''


def test_avgpool3d_pad_mode_test():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': (5, 6, 7), "strides": (5, 7, 8), "pad_mode": "test", "pad": 0,
                    "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试, pad_mode not str
the `pad_mode` should be str and must be in `['VALID', 'SAME', 'PAD']`
'''


def test_avgpool3d_pad_mode_not_str():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': (5, 6, 7), "strides": (5, 7, 8), "pad_mode": 3.2, "pad": 0,
                    "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试, pad_mode='valid' and pad=2
when pad is not 0, pad_mode should be set as 'pad'
'''


def test_avgpool3d_2x3x7x8x9_pad_mode_valid_pad_not_0():
    with pytest.raises(ValueError):
        AvgPool3D(kernel_size=1, strides=1, pad_mode="valid", pad=2,
                  ceil_mode=False, count_include_pad=True,
                  divisor_override=0, data_format="NCDHW")


'''
TEST_SUMMARY: avgpool3d 算子测试, pad_mode='same' and pad=-1
'''


def test_avgpool3d_pad_mode_same_pad_neg():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': (5, 6, 7), "strides": (5, 7, 8), "pad_mode": 'same', "pad": -1,
                    "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试, pad_mode='pad' and pad=3.2
the type of `pad` should be one of ['int', 'tuple']
'''


def test_avgpool3d_pad_mode_pad_pad_float():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': (5, 6, 7), "strides": (5, 7, 8), "pad_mode": 'pad', "pad": 3.2,
                    "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试, pad_mode='pad' and pad=3.2
the type of `pad` should be one of ['int', 'tuple']
'''


def test_avgpool3d_pad_mode_same_pad_float():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': (5, 6, 7), "strides": (5, 7, 8), "pad_mode": 'same', "pad": 3.2,
                    "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试, pad is tuple and len is 5
'''


def test_avgpool3d_pad_tuple_len_5():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': (5, 6, 7), "strides": (5, 7, 8), "pad_mode": 'same',
                    "pad": (0, 0, 0, 0, 0),
                    "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试, pad is tuple and len is 7
'''


def test_avgpool3d_pad_tuple_len_7():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': (5, 6, 7), "strides": (5, 7, 8), "pad_mode": 'pad',
                    "pad": (0, 0, 0, 0, 0, 1, 2),
                    "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试, pad is tuple and dtype is not int
'''


def test_avgpool3d_pad_tuple_not_int():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': (5, 6, 7), "strides": (5, 7, 8), "pad_mode": 'pad',
                    "pad": (3.2, 0, 0, 0, 0, 1),
                    "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试, pad is  list
the type of `pad` should be one of ['int', 'tuple']
'''


def test_avgpool3d_pad_list():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': (5, 6, 7), "strides": (5, 7, 8), "pad_mode": 'pad',
                    "pad": [0, 0, 0, 0, 0, 0],
                    "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试, ceil_mode not bool
the type of `ceil_mode` should be bool
'''


def test_avgpool3d_ceil_mode_not_bool():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': (5, 6, 7), "strides": (5, 7, 8), "pad_mode": 'pad', "pad": 0,
                    "ceil_mode": 123, "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: avgpool3d 算子测试, count_include_pad not bool
the type of `count_include_pad` should be bool
'''


def test_avgpool3d_count_include_pad_not_bool():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16).astype(np.float32))
    fact = AvgPool3DMock(
        attributes={'kernel_size': (5, 6, 7), "strides": (5, 7, 8), "pad_mode": 'pad', "pad": 0,
                    "ceil_mode": False, "count_include_pad": "test", "data_format": "NCDHW"},
        inputs=[x])
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:avgpool3d 算子测试, divisor_override not int
`divisor_override` in `AvgPool3D` must be int
'''


def test_avgpool3d_divisor_override_float():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16))
    fact = AvgPool3DMock(attributes={'kernel_size': 1, "strides": 1, "pad_mode": "valid", "pad": 0,
                                     "ceil_mode": False, "count_include_pad": True,
                                     "divisor_override": 2.3, "data_format": "NCDHW"},
                         inputs=[x])
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:avgpool3d 算子测试,divisor_override is -1, fp16
 `divisor_override` in `AvgPool3D` should be an int and must >= 0
'''


def test_avgpool3d_divisor_override_neg():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16))
    fact = AvgPool3DMock(attributes={'kernel_size': 1, "strides": 1, "pad_mode": "valid", "pad": 0,
                                     "ceil_mode": False, "count_include_pad": False,
                                     "divisor_override": -1, "data_format": "NCDHW"},
                         inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:avgpool3d 算子测试,data_format is nchw
only support NCDHW
'''


def test_avgpool3d_nchw():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16))
    fact = AvgPool3DMock(attributes={'kernel_size': 1, "strides": 1, "pad_mode": "valid", "pad": 0,
                                     "ceil_mode": False, "count_include_pad": False,
                                     "divisor_override": 2, "data_format": "NCHW"},
                         inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:avgpool3d 算子测试,data_format is not str
the `format` should be str and must be in `['NCDHW']`
'''


def test_avgpool3d_data_format_not_str():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16))
    fact = AvgPool3DMock(attributes={'kernel_size': 1, "strides": 1, "pad_mode": "valid", "pad": 0,
                                     "ceil_mode": False, "count_include_pad": False,
                                     "divisor_override": 2, "data_format": (1, 2)},
                         inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:avgpool3d 算子测试,input 4d
'''


def test_avgpool3d_input_4d():
    x = Tensor(np.random.randn(3, 7, 8, 9).astype(np.float16))
    fact = AvgPool3DMock(attributes={'kernel_size': 1, "strides": 1, "pad_mode": "valid", "pad": 0,
                                     "ceil_mode": False, "count_include_pad": False,
                                     "divisor_override": 2, "data_format": 'NCDHW'},
                         inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:avgpool3d 算子测试, input 6d
'''


def test_avgpool3d_input_6d():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9, 2).astype(np.float16))
    fact = AvgPool3DMock(attributes={'kernel_size': 1, "strides": 1, "pad_mode": "valid", "pad": 0,
                                     "ceil_mode": False, "count_include_pad": True,
                                     "divisor_override": 2, "data_format": "NCDHW"},
                         inputs=[x])
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:avgpool3d 算子测试, input dtype is int32
the type of `x` should be subclass of Float16,Float32
'''


def test_avgpool3d_input_int32():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.int32))
    fact = AvgPool3DMock(attributes={'kernel_size': 1, "strides": 1, "pad_mode": "valid", "pad": 0,
                                     "ceil_mode": False, "count_include_pad": True,
                                     "divisor_override": 2, "data_format": "NCDHW"},
                         inputs=[x])
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:avgpool3d 算子测试, input is not tensor
'''


def test_avgpool3d_input_not_tensor():
    x = np.random.randn(2, 3, 7, 8, 9).astype(np.float16)
    net = AvgPool3D(kernel_size=1, strides=1, pad_mode="valid", pad=0,
                    ceil_mode=False, count_include_pad=True,
                    divisor_override=2, data_format="NCDHW")
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(x)
