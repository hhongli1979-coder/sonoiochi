from ..share.ops.primitive.tile_ops import TileFactory
from ..share.meta import AnyNetFactory
from ..share.ops.primitive.tile_ops import Tile
import numpy as np
import pytest

'''
TEST_SUMMARY:tile算子正反向测试，input_shape=(1, 1), output_shape=(256,1), mul=(256, 1), dtype=fp32
'''


def test_tile_input_1x1_output_256x1_mul_256x1():
    fact = TileFactory((1, 1), (256, 1), (256, 1))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:tile算子正反向测试，input_shape=(1, ), output_shape=(32, ), mul=(32, ), dtype=fp32
'''


def test_tile_input_1_output_32_mul_32():
    fact = TileFactory((1,), (32,), (32,))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:tile算子反向测试，input_shape=(), output_shape=(1, ), mul=(), dtype=fp32
'''


def test_tile_grad_output_1():
    fact = TileFactory((), (1,), ())
    fact.grad_cmp()


'''
TEST_SUMMARY:tile算子正反向测试，input_shape=(1024, 81, 1), output_shape=(1024, 81, 4), mul=(1, 1, 4), dtype=fp32
'''


def test_tile_input_1024x81x1_output_1024x81x4_mul_4():
    fact = TileFactory((1024, 81, 1), (1024, 81, 4), (1, 1, 4))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:tile算子正向测试，input_shape=(1, 1, 1, 1), output_shape=(8, 1, 1, 1), mul=(8, 1, 1, 1), dtype=fp32
'''


def test_tile_input_1x1x1x1_output_8x1x1x1_mul_8x1x1x1():
    fact = TileFactory((8, 1, 1, 1), (8, 2048, 1, 1), (1, 2048, 1, 1))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:tile算子正向测试，input_shape=(8, 8732, 1, 1), output_shape=(8, 8732, 4, 1), mul=(1, 1, 4, 1), dtype=int32
'''


# 忽略 Ascend GPU 环境
def test_tile_input_8x8732x1x1_output_8x8732x4x1_mul_1x1x4x1_int32():
    fact = TileFactory((8, 1, 1, 1), (8, 8732, 1, 1), (1, 8732, 1, 1), dtype=np.int32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:tile算子正向测试，input_shape=(1, 8732, 4, 1, 2, 1), output_shape=(8, 8732, 4, 1, 32, 8),
                              mul=(8, 1, 1, 1, 16, 8) , dtype=int32
            tile 算子反向调用 ReduceSum 算子, ReduceSum 算子目前限制只支持 0-8D
'''


# 忽略 Ascend GPU 环境
def test_tile_input_8x1024x4x1x32x8_output_8x8732x4x1_mul_1x1x4x1_float32():
    input_shape = (1, 1024, 4, 1, 2, 1)
    output_shape = (8, 1024, 4, 1, 32, 8)
    mul = (8, 1, 1, 1, 16, 8)
    fact = TileFactory(input_shape, output_shape, mul, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:tile算子正向测试，input_shape=(20480, 1), output_shape=(20480, 21128), mul=(1, 21128), dtype=fp32
'''


def test_tile_input_20480x1_output_20480x21128_mul_1x21128():
    fact = TileFactory((20480, 1), (20480, 21128), (1, 21128), dtype=np.float32)
    fact.forward_cmp()
    fact.loss = 0.001
    fact.grad_cmp()


'''
TEST_SUMMARY:tile算子正向测试，input_shape=(1,), output_shape=(10240,), mul=(10240,), dtype=ffp32
'''


def test_tile_input_1_output_10240_mul_10240():
    fact = TileFactory((1,), (10240,), (10240,), dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:tile算子反向测试，input_shape=(1, 21128), output_shape=(160, 21128), mul=(160, 1), dtype=fp32
'''


def test_tile_grad_input_1x21128_output_160x21128_mul_160x1():
    fact = TileFactory((1, 21128), (160, 21128), (160, 1))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:tile算子正反向测试，input_type = tensor, input_shape=(3,3), mul = (1,1), dtype=fp16
'''


def test_tile_input_dtype_float16():
    mul = (1, 1)
    input_shape = (3, 3)
    output_shape = (3, 3)
    fact = TileFactory(input_shape, output_shape, mul, dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:tile算子正反向测试，input_type = tensor, input_shape=(3,3), mul = (1,1), dtype=fp64
'''


def test_tile_input_dtype_float64():
    mul = (1, 1)
    input_shape = (3, 3)
    output_shape = (3, 3)
    fact = TileFactory(input_shape, output_shape, mul, dtype=np.float64)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:tile算子正反向测试，input_type = tensor, input_shape=(3,3), mul = (1,1), dtype=int16
'''


def test_tile_input_dtype_int16():
    mul = (1, 1)
    input_shape = (3, 3)
    output_shape = (3, 3)
    fact = TileFactory(input_shape, output_shape, mul, dtype=np.int16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:tile算子正反向测试，input_type = tensor, input_shape=(3,3), mul = (1,1), dtype=int32
'''


def test_tile_input_dtype_int32():
    mul = (1, 1)
    input_shape = (3, 3)
    output_shape = (3, 3)
    fact = TileFactory(input_shape, output_shape, mul, dtype=np.int32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:tile算子正向测试，input_type=np, dtype=fp32
'''


def test_tile_input_tuple():
    mul = (2, 3)
    input_shape = (3, 3)
    input_np = np.random.randn(*input_shape).astype(np.float32)
    net = Tile(mul)
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        fact(input_np)


'''
TEST_SUMMARY:tile算子正向测试，input_type = tensor,input_shape=(3,3,3), mul = (2,2), dtype=fp32
'''


def test_tile_input_mul_length_lt_input_shape():
    mul = (2, 2)
    input_shape = (3, 3, 3)
    output_shape = (3, 3)
    fact = TileFactory(input_shape, output_shape, mul, dtype=np.float32)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:tile算子正向测试，input_type = tensor,input_shape=(3,), mul = 2, dtype=fp32
'''


def test_tile_input_mul_int():
    mul = 2
    input_shape = (3,)
    output_shape = (3, 3)
    fact = TileFactory(input_shape, output_shape, mul, dtype=np.float32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:tile算子正向测试，input_type = tensor, input_shape=(3,), mul = 2.2, dtype=fp32
'''


def test_tile_input_mul_float():
    mul = 2.2
    input_shape = (3,)
    output_shape = (3, 3)
    fact = TileFactory(input_shape, output_shape, mul, dtype=np.float32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:tile算子正向测试，input_type = tensor, input_shape=(3,3), mul = (2.2,2.2), dtype=fp32
'''


def test_tile_input_mul_tuple_float():
    mul = (2.2, 2.2)
    input_shape = (3, 3)
    output_shape = (3, 3)
    fact = TileFactory(input_shape, output_shape, mul, dtype=np.float32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:tile算子正向测试，input_type = tensor, input_shape=(3,3), mul = (-1,-1), dtype=fp32
'''


def test_tile_input_mul_negtive():
    mul = (-1, -1)
    input_shape = (3, 3)
    output_shape = (3, 3)
    fact = TileFactory(input_shape, output_shape, mul, dtype=np.float32)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:tile算子正向测试，input_type = tensor, input_shape=(3,3), mul = (0,0), dtype=fp32
'''


def test_tile_input_mul_zero():
    mul = (0, 0)
    input_shape = (3, 3)
    output_shape = (3, 3)
    fact = TileFactory(input_shape, output_shape, mul, dtype=np.float32)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:tile算子正向测试，input_type = tensor, input_shape=(3,3), mul = [2,2], dtype=fp32
'''


def test_tile_input_mul_list_int():
    mul = [2, 2]
    input_shape = (3, 3)
    output_shape = (3, 3)
    fact = TileFactory(input_shape, output_shape, mul, dtype=np.float32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:tile算子正向测试，input_type = tensor, input_shape=(3,3), mul = [2.2,2.2], dtype=fp32
'''


def test_tile_input_mul_list_float():
    mul = [2.2, 2.2]
    input_shape = (3, 3)
    output_shape = (3, 3)
    fact = TileFactory(input_shape, output_shape, mul, dtype=np.float32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:tile算子正反向测试，input_type = tensor, input_shape=(3,3), mul = (1,1,1), dtype=fp32
'''


def test_tile_input_mul_gt_len_shape():
    mul = (1, 1, 2)
    input_shape = (3, 3)
    output_shape = (1, 3, 6)
    fact = TileFactory(input_shape, output_shape, mul, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:tile算子正反向测试，input_type = tensor, input_shape=(3,3), mul = (1,1,1), dtype=fp32
'''


@pytest.mark.parametrize("inputs", ["1", 1, [0.1], None])
def test_tile_input_not_tensor(inputs):
    mul = (2, 3)
    net = Tile(mul)
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        fact(inputs)
