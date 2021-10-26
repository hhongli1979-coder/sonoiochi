from ..share.ops.primitive.unsortedsegmentprod_ops import UnsortedSegmentProdFactory
from ..share.meta import AnyNetFactory
from ..share.ops.primitive.unsortedsegmentprod_ops import UnsortedSegmentProd
from mindspore import Tensor
import numpy as np
import pytest

'''
TEST_SUMMARY:
unsortedsegmentprod,input_shape=(3,),segment_ids=(2,0,1), num_segments=3
'''


def test_unsortedsegmentprod_input_3_segments_2x0x1_numseg_3():
    fact = UnsortedSegmentProdFactory(input_shape=(3,), segment_ids=(2, 0, 1),
                                      num_segments=3, dtype1=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:
unsortedsegmentprod,input_shape=(3,4),segment_ids=(2,1,0), num_segments=3
'''


def test_unsortedsegmentprod_input_3x4_segments_neg1x1x0_numseg_3():
    fact = UnsortedSegmentProdFactory(input_shape=(3, 4),
                                      segment_ids=(2, 1, 0),
                                      num_segments=3, dtype1=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:
unsortedsegmentprod,input_shape=(3,3,3),segment_ids=(2,0,1), num_segments=3
'''


def test_unsortedsegmentprod_input_3x3x3_segments_2x0x1_numseg_3():
    fact = UnsortedSegmentProdFactory(input_shape=(3, 3, 3),
                                      segment_ids=(2, 0, 1),
                                      num_segments=3, dtype1=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:
unsortedsegmentprod,input_shape=(5,2,32),
segment_ids=(2,0,1,1,3), num_segments=5
'''


def test_unsortedsegmentprod_input_5x2x32_segments_2x0x1x1x3_numseg_5():
    fact = UnsortedSegmentProdFactory(input_shape=(5, 2, 32),
                                      segment_ids=(2, 0, 1, 1, 3),
                                      num_segments=5, dtype1=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:
unsortedsegmentprod,input_shape=(5,2,3,28),
segment_ids=(2,0,1,1,3), num_segments=5
'''


def test_unsortedsegmentprod_input_5x2x32x28_segments_2x0x1x1x3_numseg_5():
    fact = UnsortedSegmentProdFactory(input_shape=(5, 2, 32, 28),
                                      segment_ids=(2, 0, 1, 1, 3),
                                      num_segments=5, dtype1=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:
unsortedsegmentprod,input_shape=(2,2,32,2,12),segment_ids=(1,0), num_segments=2
'''


def test_unsortedsegmentprod_input_2x2x32x2x12_segments_1x0_numseg_2():
    fact = UnsortedSegmentProdFactory(input_shape=(2, 2, 32, 2, 12),
                                      segment_ids=(1, 0),
                                      num_segments=2, dtype1=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:
unsortedsegmentprod,input_shape=(2, 2, 3, 2,12,22),
segment_ids=(1,0), num_segments=2
'''


def test_unsortedsegmentprod_input_2x2x3x2x12_segments_1x0_numseg_2():
    fact = UnsortedSegmentProdFactory(input_shape=(2, 2, 3, 2, 12, 22),
                                      segment_ids=(1, 0),
                                      num_segments=3, dtype1=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:
unsortedsegmentprod,input_shape=(3,1),
segment_ids=(2,0,1), num_segments=3, dtype1=int32
tensorflow grad not support int32
'''


def test_unsortedsegmentprod_input_3x1_segments_2x0x1_numseg_3_dtype1_int32():
    fact = UnsortedSegmentProdFactory(input_shape=(3, 1),
                                      segment_ids=(2, 0, 1),
                                      num_segments=3, dtype1=np.int32)
    fact.forward_cmp()


'''
TEST_SUMMARY:
Test operator unsortedsegmentprod,
input_shape=(3,4),segment_ids=(2,0,1), num_segments=2
'''


def test_unsortedsegmentprod_input_3x3_segments_0x1x1_numseg_1():
    input1 = np.array([[1, 2, 3], [4, 5, 6], [4, 2, 1]]).astype(np.int32)
    segments = np.array([0, 1, 1]).astype(np.int32)
    num_segments = 1
    net = UnsortedSegmentProd(num_segments)
    fact = AnyNetFactory(net=net)
    out1 = fact(Tensor(input1), Tensor(segments))
    except_out = np.array([[1, 2, 3]])
    assert out1.asnumpy().all() == except_out.all()


'''
TEST_SUMMARY:
unsortedsegmentprod,input_shape=(3,1),
segment_ids=(2,0,1), num_segments=3, dtype1=int32
For 'UnsortedSegmentProd' type of `x` should be in [Tensor[Float16], 
Tensor[Float32], Tensor[Int32]]
'''


def test_unsortedsegmentprod_input_3x1_segments_2x0x1_numseg_3_dtype1_fp64():
    fact = UnsortedSegmentProdFactory(input_shape=(3, 1),
                                      segment_ids=(2, 0, 1),
                                      num_segments=3, dtype1=np.float64)
    with pytest.raises(TypeError) as err:
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:
unsortedsegmentprod,input_shape=(3,1),segment_ids=(2,0,1),
num_segments=3, dtype1=int32
'''


def test_unsortedsegmentprod_input_3x1_segments_2x0x1_numseg_3_dtype1_int8():
    fact = UnsortedSegmentProdFactory(input_shape=(3, 1),
                                      segment_ids=(2, 0, 1),
                                      num_segments=3, dtype1=np.int8)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:
unsortedsegmentprod,input_shape=(3,1),segment_ids=(2,0,1),
num_segments=3, dtype1=int32
For 'UnsortedSegmentProd' type of `segment_ids` should be in [Tensor[Int32]]
'''


def test_unsortedsegmentprod_input_3x1_segments_2x0x1_numseg_3_dtype2_int8():
    fact = UnsortedSegmentProdFactory(input_shape=(3, 1),
                                      segment_ids=(2, 0, 1),
                                      num_segments=3, dtype2=np.int8)
    with pytest.raises(TypeError) as err:
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:
unsortedsegmentprod,input_shape=(3,1),segment_ids=(2,0,1),
 num_segments=3, dtype1=int32
'''


def test_unsortedsegmentprod_input_3x1_segments_2x0x1_numseg_3_dtype2_fp32():
    fact = UnsortedSegmentProdFactory(input_shape=(3, 1),
                                      segment_ids=(2, 0, 1),
                                      num_segments=3, dtype2=np.float32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:
unsortedsegmentprod,input_shape=(4,3),segment_ids=(2,0,1), num_segments=3
For 'UnsortedSegmentProd' the `first shape of input_x` should 
be equal to length of segments_id:
'''


def test_unsortedsegmentprod_segments_less_of_range():
    input_shape = (4, 3)
    segment_ids = [2, 0, 1]
    num_segments = 3
    input_a = np.random.randn(*input_shape).astype(np.float32)
    segments = np.array(segment_ids).astype(np.int32)
    net = UnsortedSegmentProd(num_segments)
    fact = AnyNetFactory(net=net)
    with pytest.raises(ValueError) as err:
        out1 = fact(Tensor(input_a), Tensor(segments))


'''
TEST_SUMMARY:
Test operator unsortedsegmentprod,input is string
For 'UnsortedSegmentProd' the type of `input_x` should be subclass of Tensor
'''


def test_unsortedsegmentprod_input_is_str():
    input_str = '3'
    segment_ids = [2, 0, 1]
    num_segments = 3
    segments = np.array(segment_ids).astype(np.int32)
    net = UnsortedSegmentProd(num_segments)
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        out1 = fact(input_str, Tensor(segments))


'''
TEST_SUMMARY:
Test operator unsortedsegmentprod,input is int
For 'UnsortedSegmentProd' the type of `input_x` should be subclass of Tensor
'''


def test_unsortedsegmentprod_input_is_int():
    input_int = 1
    segment_ids = [2, 0, 1]
    num_segments = 3
    segments = np.array(segment_ids).astype(np.int32)
    net = UnsortedSegmentProd(num_segments)
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        out1 = fact(input_int, Tensor(segments))


'''
TEST_SUMMARY:
Test operator unsortedsegmentprod,input is tuple
For 'UnsortedSegmentProd' the type of `input_x` should be subclass of Tensor
'''


def test_unsortedsegmentprod_input_is_tuple():
    input_tup = (3, 4)
    segment_ids = [2, 0, 1]
    num_segments = 3
    segments = np.array(segment_ids).astype(np.int32)
    net = UnsortedSegmentProd(num_segments)
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        out1 = fact(input_tup, Tensor(segments))


'''
TEST_SUMMARY:
Test operator unsortedsegmentprod,input is np
For 'UnsortedSegmentProd' the type of `input_x` should be subclass of Tensor
'''


def test_unsortedsegmentprod_input_is_np():
    input_np = np.random.randn(*(3, 4)).astype(np.float32)
    segment_ids = [2, 0, 1]
    num_segments = 3
    segments = np.array(segment_ids).astype(np.int32)
    net = UnsortedSegmentProd(num_segments)
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        out1 = fact(input_np, Tensor(segments))


'''
TEST_SUMMARY:
Test operator unsortedsegmentprod,segment_ids is np
'''


def test_unsortedsegmentprod_segments_is_np():
    input_np1 = np.random.randn(*(3, 4)).astype(np.float32)
    segment_ids = [2, 0, 1]
    num_segments = 3
    segments = np.array(segment_ids).astype(np.int32)
    net = UnsortedSegmentProd(num_segments)
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        out1 = fact(Tensor(input_np1), segments)


'''
TEST_SUMMARY:
Test operator unsortedsegmentprod,segment_ids is tuple
'''


def test_unsortedsegmentprod_segments_is_tuple():
    input_tuple = np.random.randn(*(3, 4)).astype(np.float32)
    segment_ids = (2, 0, 1)
    num_segments = 3
    net = UnsortedSegmentProd(num_segments)
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        out1 = fact(Tensor(input_tuple), segment_ids)


'''
TEST_SUMMARY:
Test operator unsortedsegmentprod,segment_ids is list
'''


def test_unsortedsegmentprod_segments_is_list():
    input_list = np.random.randn(*(3, 4)).astype(np.float32)
    segment_ids = [2, 0, 1]
    num_segments = 3
    net = UnsortedSegmentProd(num_segments)
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError) as err:
        out1 = fact(Tensor(input_list), segment_ids)


'''
TEST_SUMMARY:
Test operator unsortedsegmentprod,num_segments is float
'''


def test_unsortedsegmentprod_numseg_is_float():
    input_float = np.random.randn(*(3, 4)).astype(np.float32)
    segment_ids = [2, 0, 1]
    num_segments = 3.0
    segments = np.array(segment_ids).astype(np.int32)
    net = UnsortedSegmentProd(num_segments)
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError) as err:
        out1 = fact(Tensor(input_float), Tensor(segments))
    assert "the type of `num_segments` should be int" in str(err.value)


'''
TEST_SUMMARY:
Test operator unsortedsegmentprod,num_segments is tensor
the type of `num_segments` should be int
'''


def test_unsortedsegmentprod_numseg_is_tensor():
    input_ten = np.random.randn(*(3, 4)).astype(np.float32)
    segment_ids = [2, 0, 1]
    num_segments = (3, 0)
    segments = np.array(segment_ids).astype(np.int32)
    net = UnsortedSegmentProd(Tensor(num_segments))
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        out1 = fact(Tensor(input_ten), Tensor(segments))


'''
TEST_SUMMARY:
Test operator unsortedsegmentprod,num_segments=0
the `num_segments` should be an int and must greater than 0
'''


def test_unsortedsegmentprod_numseg_is_zero():
    input_zero = np.random.randn(*(3, 4)).astype(np.float32)
    segment_ids = [2, 0, 1]
    num_segments = 0
    segments = np.array(segment_ids).astype(np.int32)
    net = UnsortedSegmentProd(num_segments)
    fact = AnyNetFactory(net=net)
    with pytest.raises(ValueError) as err:
        out1 = fact(Tensor(input_zero), Tensor(segments))
    assert "should be an int and must > 0" in str(err.value)


'''
TEST_SUMMARY:
Test operator unsortedsegmentprod,num_segments=-1
the `num_segments` should be an int and must greater than 0
'''


def test_unsortedsegmentprod_numseg_is_neg1():
    input_neg = np.random.randn(*(3, 4)).astype(np.float32)
    segment_ids = [2, 0, 1]
    num_segments = -1
    segments = np.array(segment_ids).astype(np.int32)
    net = UnsortedSegmentProd(num_segments)
    fact = AnyNetFactory(net=net)
    with pytest.raises(ValueError):
        out1 = fact(Tensor(input_neg), Tensor(segments))


'''
TEST_SUMMARY:
unsortedsegmentprod,input_shape=(3,4),segment_ids=(-2,1,0), num_segments=3
'''


def test_unsortedsegmentprod_input_3x4_segments_id_neg2x1x0_numseg_3():
    fact = UnsortedSegmentProdFactory(input_shape=(3, 4),
                                      segment_ids=(-2, 1, 0),
                                      num_segments=3, dtype1=np.float16)
    with pytest.raises(RuntimeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:
unsortedsegmentprod,input_shape=(3,4),segment_ids=(9999,1,0), num_segments=3
'''


def test_unsortedsegmentprod_input_3x4_segments_9999x1x0_numseg_3():
    fact = UnsortedSegmentProdFactory(input_shape=(3, 4),
                                      segment_ids=(9999, 1, 0),
                                      num_segments=3, dtype1=np.float16)
    with pytest.raises(RuntimeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:
unsortedsegmentprod,input_shape=(3,4),
num_segments > len(segment_ids)
'''


def test_unsortedsegmentprod_input_3x4_segments_2x1x3_numseg_5():
    fact = UnsortedSegmentProdFactory(input_shape=(3, 4),
                                      segment_ids=(2, 1, 3),
                                      num_segments=5, dtype1=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:
unsortedsegmentprod,input_shape=(3,4),num_segments < len(segment_ids)
tensorflow not support segment_id value laeger than
 num_segments, so not compare
'''


def test_unsortedsegmentprod_input_3x4_segments_2x1x4_numseg_2():
    fact = UnsortedSegmentProdFactory(input_shape=(3, 4),
                                      segment_ids=(2, 1, 4),
                                      num_segments=2, dtype1=np.float16)
    fact.forward_mindspore_impl()
    out = fact.forward_mindspore_impl()
    fact.out_grad_np = np.random.randn(*(out.shape)).astype(np.float16)
    fact.grad_mindspore_impl()
