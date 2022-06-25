from mindspore import Tensor
from mindspore.common import dtype as mstype
import numpy as np
import pytest
from ..share import AnyNetFactory
from ..share.ops.primitive.cross_ops import Cross
from ..share.ops.primitive import CrossMock

'''
TEST_SUMMARY: test cross with x1 shape [1, 2, 3] and x2 shape [1, 2, 3]
              x1 type and x2 type : int32
              dim : 2
'''


def test_cross_input_1x2x3_dim_2_data_int32():
    input_list = []
    input_list.append(Tensor(np.random.randn(1, 2, 3).astype(np.int32)))
    input_list.append(Tensor(np.random.randn(1, 2, 3).astype(np.int32)))
    fact = CrossMock(attributes={'dim': 2}, inputs=input_list)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test cross with x1 shape [1, 2, 3] and x2 shape [1, 2, 3]
              x1 type and x2 type : float16
              dim : 2
'''


def test_cross_input_1x2x3_dim_2_data_float16():
    input_list = []
    input_list.append(Tensor(np.random.randn(1, 2, 3).astype(np.float16)))
    input_list.append(Tensor(np.random.randn(1, 2, 3).astype(np.float16)))
    fact = CrossMock(attributes={'dim': 2}, inputs=input_list)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test cross with x1 shape [1, 2, 3] and x2 shape [1, 2, 3]
              x1 type and x2 type : float32
              dim : 2
'''


def test_cross_input_1x2x3_dim_2_data_float32():
    input_list = []
    input_list.append(Tensor(np.random.randn(1, 2, 3).astype(np.float32)))
    input_list.append(Tensor(np.random.randn(1, 2, 3).astype(np.float32)))
    fact = CrossMock(attributes={'dim': 2}, inputs=input_list)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test cross with inconsistent input_type
              x1 type : int8
              x2 type : int64 (TypeError)
'''
def test_cross_out_input_type_error_inconsistent():
    input_list = []
    input_list.append(Tensor(np.random.randn(1, 2, 3).astype(np.int8)))
    input_list.append(Tensor(np.random.randn(1, 2, 3).astype(np.int64)))
    fact = CrossMock(attributes={'dim': 2}, inputs=input_list)
    with pytest.raises(TypeError):
        fact.forward_cmp()
        fact.grad_cmp()

'''
TEST_SUMMARY: test cross with invalid input (not a Tensor)
              x1 type : int8  not tensor
              x2 type : int8  not tensor
'''
def test_cross_input_type_error_not_tesnor():
    input_list = []
    input_list.append(Tensor(np.random.randn(1, 2, 3).astype(np.int8)))
    input_list.append(Tensor(np.random.randn(1, 2, 3).astype(np.int8)))
    fact = CrossMock(attributes={'dim': 2}, inputs=input_list)
    fact.input_x1 = fact.input_x1.asnumpy()
    with pytest.raises(TypeError):
        fact.forward_cmp()
        fact.grad_cmp()

'''
TEST_SUMMARY: test cross with input_shape_size_error(x1_shape_size and x2_shape_size have not the same size)
              x1 shape size : 4
              x2 shape size : 3
'''
def test_cross_input_shape_size_error():
    input_list = []
    input_list.append(Tensor(np.random.randn(1, 2, 3, 4).astype(np.int8)))
    input_list.append(Tensor(np.random.randn(1, 2, 3).astype(np.int8)))
    fact = CrossMock(attributes={'dim': 2}, inputs=input_list)
    with pytest.raises(ValueError):
        fact.forward_cmp()
        fact.grad_cmp()


'''
TEST_SUMMARY: test cross with input_shape_error(x1_shape and x2_shape have not the same shape)
              x1 shape : (1, 3, 3)
              x2 shape : (1, 2, 3)
'''
def test_cross_input_shape_error():
    input_list = []
    input_list.append(Tensor(np.random.randn(1, 3, 3).astype(np.int8)))
    input_list.append(Tensor(np.random.randn(1, 2, 3).astype(np.int8)))
    fact = CrossMock(attributes={'dim': 2}, inputs=input_list)
    with pytest.raises(ValueError):
        fact.forward_cmp()
        fact.grad_cmp()


'''
TEST_SUMMARY: test cross with dim_error(The size of inputs `dim` not be 3)
'''
def test_cross_dim_error():
    input_list = []
    input_list.append(Tensor(np.random.randn(1, 2, 3).astype(np.float32)))
    input_list.append(Tensor(np.random.randn(1, 2, 3).astype(np.float32)))
    fact = CrossMock(attributes={'dim': 0}, inputs=input_list)
    with pytest.raises(ValueError):
        fact.forward_cmp()
        fact.grad_cmp()


'''
TEST_SUMMARY: test cross with dim_range_error(`dim` is out of range)
'''
def test_cross_dim_range_error():
    input_list = []
    input_list.append(Tensor(np.random.randn(1, 2, 3, 3).astype(np.float32)))
    input_list.append(Tensor(np.random.randn(1, 2, 3, 3).astype(np.float32)))
    fact = CrossMock(attributes={'dim': 4}, inputs=input_list)
    with pytest.raises(ValueError):
        fact.forward_cmp()
        fact.grad_cmp()


'''
TEST_SUMMARY: test cross with default_dim
'''
def test_cross_default_dim():
    input_list = []
    input_list.append(Tensor(np.random.randn(2, 2, 3, 3).astype(np.int32)))
    input_list.append(Tensor(np.random.randn(2, 2, 3, 3).astype(np.int32)))
    net = Cross()
    out_mindspore = net(input_list[0],input_list[1])


'''
TEST_SUMMARY: test cross with 0D_tensor
              x1 type and x2 type : float32
              dim : 0
'''
def test_cross_0D_tensor():
    input_list = []
    input_list.append(Tensor(np.array(0.1).astype(np.float32)))
    input_list.append(Tensor(np.array(0.1).astype(np.float32)))
    fact = CrossMock(attributes={'dim': 0}, inputs=input_list)
    with pytest.raises(ValueError):
        fact.forward_cmp()
        fact.grad_cmp()


'''
TEST_SUMMARY: test cross with x1 shape [3] and x2 shape [3]
              x1 type and x2 type : int32
              dim : 0
'''
def test_cross_1D_tensor():
    input_list = []
    input_list.append(Tensor(np.random.randn(3).astype(np.int32)))
    input_list.append(Tensor(np.random.randn(3).astype(np.int32)))
    fact = CrossMock(attributes={'dim': 0}, inputs=input_list)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test cross with x1 shape [3, 1] and x2 shape [3, 1]
              x1 type and x2 type : int32
              dim : 0
'''
def test_cross_2D_tensor():
    input_list = []
    input_list.append(Tensor(np.random.randn(3, 1).astype(np.int32)))
    input_list.append(Tensor(np.random.randn(3, 1).astype(np.int32)))
    fact = CrossMock(attributes={'dim': 0}, inputs=input_list)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test cross with x1 shape [3, 1, 1] and x2 shape [3, 1, 1]
              x1 type and x2 type : int32
              dim : 0
'''
def test_cross_3D_tensor():
    input_list = []
    input_list.append(Tensor(np.random.randn(3, 1, 1).astype(np.int32)))
    input_list.append(Tensor(np.random.randn(3, 1, 1).astype(np.int32)))
    fact = CrossMock(attributes={'dim': 0}, inputs=input_list)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test cross with x1 shape [3, 1, 3, 3] and x2 shape [3, 1, 3, 3]
              x1 type and x2 type : int32
              dim : 0
'''
def test_cross_4D_tensor():
    input_list = []
    input_list.append(Tensor(np.random.randn(3, 1, 3, 3).astype(np.int32)))
    input_list.append(Tensor(np.random.randn(3, 1, 3, 3).astype(np.int32)))
    fact = CrossMock(attributes={'dim': 0}, inputs=input_list)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test cross with x1 shape [3, 1, 3, 3, 2] and x2 shape [3, 1, 3, 3, 2]
              x1 type and x2 type : int32
              dim : 0
'''
def test_cross_5D_tensor():
   input_list = []
   input_list.append(Tensor(np.random.randn(3, 1, 3, 3, 2).astype(np.int32)))
   input_list.append(Tensor(np.random.randn(3, 1, 3, 3, 2).astype(np.int32)))
   fact = CrossMock(attributes={'dim': 0}, inputs=input_list)
   fact.forward_cmp()
   fact.grad_cmp()


'''
TEST_SUMMARY: test cross with x1 shape [3, 1, 3, 3, 2, 3] and x2 shape [3, 1, 3, 3, 2, 3]
              x1 type and x2 type : int32
              dim : 0
'''
def test_cross_6D_tensor():
   input_list = []
   input_list.append(Tensor(np.random.randn(3, 1, 3, 3, 2, 3).astype(np.int32)))
   input_list.append(Tensor(np.random.randn(3, 1, 3, 3, 2, 3).astype(np.int32)))
   fact = CrossMock(attributes={'dim': 0}, inputs=input_list)
   fact.forward_cmp()
   fact.grad_cmp()


'''
TEST_SUMMARY: test cross with x1 shape [3, 1, 3, 3, 2, 3, 3] and x2 shape [3, 1, 3, 3, 2, 3, 3]
              x1 type and x2 type : int32
              dim : 0
'''
def test_cross_7D_tensor():
    input_list = []
    input_list.append(Tensor(np.random.randn(3, 1, 3, 3, 2, 3, 3).astype(np.int32)))
    input_list.append(Tensor(np.random.randn(3, 1, 3, 3, 2, 3, 3).astype(np.int32)))
    fact = CrossMock(attributes={'dim': 0}, inputs=input_list)
    fact.forward_cmp()
    fact.grad_cmp()
