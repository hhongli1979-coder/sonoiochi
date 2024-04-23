import mindspore as ms
from mindspore.ops import composite as C
from mindspore import context
from functools import reduce
import numpy as np
import pytest

reduce_ms = C.reduce

@ms.jit
def add_jit(x,y):
    return x+y

@ms.jit 
def multiply_jit(x,y):
    return x*y

@ms.jit
def sub_jit(x,y):
    return x-y

@ms.jit
def op_noinit_jit(op,x):
    return reduce_ms(op,x)

@ms.jit
def op_init_jit(op,x,init):
    return reduce_ms(op,x,init)

@ms.jit
def test_add_tuples_1():
    a = (1,2,3,4,5)
    result = op_noinit_jit(add_jit,a)
    assert result == 15

@ms.jit
def test_add_tuples_2():
    a = (1,2,3,4,5)
    result = op_init_jit(add_jit,a,1)
    assert result == 16

@ms.jit
def test_add_tuples_3():
    a = (1.11,2.12,3.13,4.14)
    result = op_noinit_jit(add_jit,a)
    assert result == pytest.approx(10.5)

@ms.jit
def test_add_tuples_4():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = (tensor1,tensor2,tensor3,tensor4)
    result = op_noinit_jit(add_jit,a)
    assert result.asnumpy() == pytest.approx(10.5)

@ms.jit
def test_add_tuples_5():
    a = (1.11,2.12,3.13,4.14)
    result = op_init_jit(add_jit,a,1.11)
    assert result == pytest.approx(11.61)

@ms.jit
def test_add_tuples_6():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = (tensor1,tensor2,tensor3,tensor4)
    result = op_init_jit(add_jit,a,ms.Tensor([1.11],ms.float64))
    assert result.asnumpy() == pytest.approx(11.61)

@ms.jit
def test_add_tuples_7():
    a = ([1,2],[2,3],[3,4])
    result = op_noinit_jit(add_jit,a)
    assert result == [1,2,2,3,3,4]

@ms.jit
def test_add_tuples_8():
    a = ([1,2],[2,3],[3,4])
    result = op_init_jit(add_jit,a,[1,1])
    assert result == [1,1,1,2,2,3,3,4]

@ms.jit
def test_add_tuples_9():
    a = ((1,2),(2,3),(3,4))
    result = op_noinit_jit(add_jit,a)
    assert result == (1,2,2,3,3,4)

@ms.jit
def test_add_tuples_10():
    a = ((1,2),(2,3),(3,4))
    result = op_init_jit(add_jit,a,(1,1))
    assert result == (1,1,1,2,2,3,3,4)

@ms.jit
def test_add_tuples_11():
    a = ((1.1,2.1),(2.1,3.1),(3.1,4.1))
    result = op_noinit_jit(add_jit,a)
    assert result == (1.1,2.1,2.1,3.1,3.1,4.1)

@ms.jit
def test_add_tuples_12():
    a = ((1.1,2.1),(2.1,3.1),(3.1,4.1))
    result = op_init_jit(add_jit,a,(1.1,1.1))
    assert result == (1.1,1.1,1.1,2.1,2.1,3.1,3.1,4.1)

@ms.jit
def test_add_tuples_13():
    a = ([1.1,2.1],[2.1,3.1],[3.1,4.1])
    result = op_noinit_jit(add_jit,a)
    assert result == [1.1,2.1,2.1,3.1,3.1,4.1]

@ms.jit
def test_add_tuples_14():
    a = ([1.1,2.1],[2.1,3.1],[3.1,4.1])
    result = op_init_jit(add_jit,a,[1.1,1.1])
    assert result == [1.1,1.1,1.1,2.1,2.1,3.1,3.1,4.1]

@ms.jit
def test_multiply_tuples_1():
    a = (1,2,3,4,5)
    result = op_noinit_jit(multiply_jit,a)
    assert result == 120

@ms.jit
def test_multiply_tuples_2():
    a = (1,2,3,4,5)
    result = op_init_jit(multiply_jit,a,2)
    assert result == 240

@ms.jit
def test_multiply_tuples_3():
    a = (1.11,2.12,3.13,4.14)
    result = op_noinit_jit(multiply_jit,a)
    assert result ==pytest.approx(1.11*2.12*3.13*4.14)

@ms.jit
def test_multiply_tuples_4():
    a = (1.11,2.12,3.13,4.14)
    result = op_init_jit(multiply_jit,a,1.11)
    assert result ==pytest.approx(1.11*2.12*3.13*4.14*1.11)

@ms.jit
def test_multiply_tuples_5():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = (tensor1,tensor2,tensor3,tensor4)
    result = op_noinit_jit(multiply_jit,a)
    assert result.asnumpy() == pytest.approx(1.11*2.12*3.13*4.14)

@ms.jit
def test_multiply_tuples_6():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = (tensor1,tensor2,tensor3,tensor4)
    result = op_init_jit(multiply_jit,a,ms.Tensor([1.11],ms.float64))
    assert result.asnumpy() == pytest.approx(1.11*2.12*3.13*4.14*1.11)

@ms.jit
def test_sub_tuples_1():
    a = (1,2)
    result = op_noinit_jit(sub_jit,a)
    assert result == (1-2)

@ms.jit
def test_sub_tuples_2():
    a = (1.1,2.1)
    result = op_noinit_jit(sub_jit,a)
    assert result == pytest.approx((1.1-2.1))

@ms.jit
def test_sub_tuples_3():
    a = (2,3)
    result = op_init_jit(sub_jit,a,1)
    assert result == ((1-2)-3)


@ms.jit
def test_sub_tuples_4():
    a = (2.1,3.1)
    result = op_init_jit(sub_jit,a,1.1)
    assert result == pytest.approx(((1.1-2.1)-3.1))

@ms.jit
def test_sub_tuples_5():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    result = op_noinit_jit(sub_jit, (tensor1,tensor2))
    assert result.asnumpy() == pytest.approx((1.11-2.12))

@ms.jit
def test_sub_tuples_6():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    result = op_init_jit(sub_jit, (tensor1,tensor2), ms.Tensor([1.11],ms.float64))
    assert result.asnumpy() == pytest.approx((1.11-2.12)-1.11)

@ms.jit
def test_empty_tuples():
    empty_tuple = ()
    result = op_init_jit(add_jit, empty_tuple,1)
    assert result == 1
    
@ms.jit
def test_single_element_tuples1():
    single_tuple = (41,)
    result = op_noinit_jit(add_jit, single_tuple)
    assert result == 41

@ms.jit
def test_single_element_tuples2():
    tensor_single = ms.Tensor([41], ms.float64)
    result = op_noinit_jit(add_jit, (tensor_single,))
    assert result == 41

@ms.jit
def test_single_element_tuples3():
    single_tuple = (41,)
    assert op_init_jit(add_jit, single_tuple, 1) == 42
    tensor_single = ms.Tensor([41], ms.float64)
    assert op_init_jit(add_jit, (tensor_single,), ms.Tensor([1], ms.float64)).asnumpy() == 42

@ms.jit
def test_single_element_tuples4():
    tensor_single = ms.Tensor([41.1], ms.float64)
    assert op_noinit_jit(add_jit, (tensor_single,)).asnumpy() == 41.1

@ms.jit
def test_single_element_tuples5():
    tensor_single = ms.Tensor([41.1], ms.float64)
    result =  op_init_jit(add_jit, (tensor_single,), ms.Tensor([1.1], ms.float64)).asnumpy()
    assert result == pytest.approx(42.2)

@ms.jit
def test_add_lists_1():
    a = [1,2,3,4,5]
    result = op_noinit_jit(add_jit,a)
    assert result == 15

@ms.jit
def test_add_lists_2():
    a = [1,2,3,4,5]
    result = op_init_jit(add_jit,a,1)
    assert result == 16

@ms.jit
def test_add_lists_3():
    a = [1.11,2.12,3.13,4.14]
    result = op_noinit_jit(add_jit,a)
    assert result == pytest.approx(10.5)

@ms.jit
def test_add_lists_4():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = [tensor1,tensor2,tensor3,tensor4]
    result = op_noinit_jit(add_jit,a)
    assert result.asnumpy() == pytest.approx(10.5)

@ms.jit
def test_add_lists_5():
    a = [1.11,2.12,3.13,4.14]
    result = op_init_jit(add_jit,a,1.11)
    assert result == pytest.approx(11.61)

@ms.jit
def test_add_lists_6():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = [tensor1,tensor2,tensor3,tensor4]
    result = op_init_jit(add_jit,a,ms.Tensor([1.11],ms.float64))
    assert result.asnumpy() == pytest.approx(11.61)

@ms.jit
def test_add_lists_7():
    a = [[1,2],[2,3],[3,4]]
    result = op_noinit_jit(add_jit,a)
    assert result == [1,2,2,3,3,4]

@ms.jit
def test_add_lists_8():
    a = [[1,2],[2,3],[3,4]]
    result = op_init_jit(add_jit,a,[1,1])
    assert result == [1,1,1,2,2,3,3,4]

@ms.jit
def test_add_lists_9():
    a = [(1,2),(2,3),(3,4)]
    result = op_noinit_jit(add_jit,a)
    assert result == (1,2,2,3,3,4)

@ms.jit
def test_add_lists_10():
    a = [(1,2),(2,3),(3,4)]
    result = op_init_jit(add_jit,a,(1,1))
    assert result == (1,1,1,2,2,3,3,4)

@ms.jit
def test_add_lists_11():
    a = [(1.1,2.1),(2.1,3.1),(3.1,4.1)]
    result = op_noinit_jit(add_jit,a)
    assert result == (1.1,2.1,2.1,3.1,3.1,4.1)

@ms.jit
def test_add_lists_12():
    a = [(1.1,2.1),(2.1,3.1),(3.1,4.1)]
    result = op_init_jit(add_jit,a,(1.1,1.1))
    assert result == (1.1,1.1,1.1,2.1,2.1,3.1,3.1,4.1)

@ms.jit
def test_add_lists_13():
    a = [[1.1,2.1],[2.1,3.1],[3.1,4.1]]
    result = op_noinit_jit(add_jit,a)
    assert result == [1.1,2.1,2.1,3.1,3.1,4.1]

@ms.jit
def test_add_lists_14():
    a = [[1.1,2.1],[2.1,3.1],[3.1,4.1]]
    result = op_init_jit(add_jit,a,[1.1,1.1])
    assert result == [1.1,1.1,1.1,2.1,2.1,3.1,3.1,4.1]

@ms.jit
def test_multiply_lists_1():
    a = [1,2,3,4,5]
    result = op_noinit_jit(multiply_jit,a)
    assert result == 120

@ms.jit
def test_multiply_lists_2():
    a = [1,2,3,4,5]
    result = op_init_jit(multiply_jit,a,2)
    assert result == 240

@ms.jit
def test_multiply_lists_3():
    a = [1.11,2.12,3.13,4.14]
    result = op_noinit_jit(multiply_jit,a)
    assert result ==pytest.approx(1.11*2.12*3.13*4.14)

@ms.jit
def test_multiply_lists_4():
    a = [1.11,2.12,3.13,4.14]
    result = op_init_jit(multiply_jit,a,1.11)
    assert result ==pytest.approx(1.11*2.12*3.13*4.14*1.11)

@ms.jit
def test_multiply_lists_5():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = [tensor1,tensor2,tensor3,tensor4]
    result = op_noinit_jit(multiply_jit,a)
    assert result.asnumpy() == pytest.approx(1.11*2.12*3.13*4.14)

@ms.jit
def test_multiply_lists_6():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = [tensor1,tensor2,tensor3,tensor4]
    result = op_init_jit(multiply_jit,a,ms.Tensor([1.11],ms.float64))
    assert result.asnumpy() == pytest.approx(1.11*2.12*3.13*4.14*1.11)

@ms.jit
def test_sub_lists_1():
    a = [1,2]
    result = op_noinit_jit(sub_jit,a)
    assert result == (1-2)

@ms.jit
def test_sub_lists_2():
    a = [1.1,2.1]
    result = op_noinit_jit(sub_jit,a)
    assert result == pytest.approx((1.1-2.1))

@ms.jit
def test_sub_tuples_3():
    a = [2,3]
    result = op_init_jit(sub_jit,a,1)
    assert result == ((1-2)-3)


@ms.jit
def test_sub_tuples_4():
    a = [2.1,3.1]
    result = op_init_jit(sub_jit,a,1.1)
    assert result == pytest.approx(((1.1-2.1)-3.1))

@ms.jit
def test_sub_lists_5():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    result = op_noinit_jit(sub_jit, [tensor1,tensor2])
    assert result.asnumpy() == pytest.approx((1.11-2.12))

@ms.jit
def test_sub_lists_6():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    result = op_init_jit(sub_jit, [tensor1,tensor2], ms.Tensor([1.11],ms.float64))
    assert result.asnumpy() == pytest.approx((1.11-2.12)-1.11)

@ms.jit
def test_empty_lists():
    empty_tuple = []
    result = op_init_jit(add_jit, empty_tuple,1)
    assert result == 1
    
@ms.jit
def test_single_element_lists1():
    single_tuple = [41,]
    result = op_noinit_jit(add_jit, single_tuple)
    assert result == 41

@ms.jit
def test_single_element_lists2():
    tensor_single = ms.Tensor([41], ms.float64)
    result = op_noinit_jit(add_jit, [tensor_single,])
    assert result == 41

@ms.jit
def test_single_element_lists3():
    single_tuple = [41,]
    assert op_init_jit(add_jit, single_tuple, 1) == 42
    tensor_single = ms.Tensor([41], ms.float64)
    assert op_init_jit(add_jit, [tensor_single,], ms.Tensor([1], ms.float64)).asnumpy() == 42

@ms.jit
def test_single_element_lists4():
    tensor_single = ms.Tensor([41.1], ms.float64)
    assert op_noinit_jit(add_jit, [tensor_single,]).asnumpy() == 41.1

@ms.jit
def test_single_element_lists5():
    tensor_single = ms.Tensor([41.1], ms.float64)
    result =  op_init_jit(add_jit, [tensor_single,], ms.Tensor([1.1], ms.float64)).asnumpy()
    assert result == pytest.approx(42.2)
    
@ms.jit
def test_add_dicts_1():
    a = {1:2,2:3,3:4,4:5,5:6}
    result = op_noinit_jit(add_jit,a)
    assert result == (1+2+3+4+5)

@ms.jit
def test_add_dicts_2():
    a = {1:2,2:3,3:4,4:5,5:6}
    result = op_noinit_jit(add_jit,a.keys())
    assert result == (1+2+3+4+5)

@ms.jit
def test_add_dicts_3():
    a = {1:2,2:3,3:4,4:5,5:6}
    result = op_noinit_jit(add_jit,a.values())
    assert result == (2+3+4+5+6)

@ms.jit
def test_add_dicts_4():
    a = {1:2,2:3,3:4,4:5,5:6}
    result = op_init_jit(add_jit,a,1)
    assert result == (1+2+3+4+5+1)

@ms.jit 
def test_add_dicts_5():
    a = {1:2,2:3,3:4,4:5,5:6}
    result = op_init_jit(add_jit,a.keys(),1)
    assert result == (1+2+3+4+5+1)

@ms.jit
def test_add_dicts_6():
    a = {1:2,2:3,3:4,4:5,5:6}
    result = op_init_jit(add_jit,a.values(),1)
    assert result == (2+3+4+5+6+1)

@ms.jit
def test_add_dicts_7():
    a = {1.11:2.12,2.12:3.13}
    result = op_noinit_jit(add_jit,a)
    assert result == pytest.approx(1.11+2.12)

@ms.jit
def test_add_dicts_8():
    a = {1.11:2.12,2.12:3.13}
    result = op_noinit_jit(add_jit,a.keys())
    assert result == pytest.approx(1.11+2.12)

@ms.jit
def test_add_dicts_9():
    a = {1.11:2.12,2.12:3.13}
    result = op_noinit_jit(add_jit,a.values())
    assert result == pytest.approx(2.12+3.13)

@ms.jit
def test_add_dicts_10():
    a = {1.11:2.12,2.12:3.13}
    result = op_init_jit(add_jit,a,1.11)
    assert result == pytest.approx(1.11+2.12+1.11)

@ms.jit
def test_add_dicts_11():
    a = {1.11:2.12,2.12:3.13}
    result = op_init_jit(add_jit,a.keys(),1.11)
    assert result == pytest.approx(1.11+2.12+1.11)

@ms.jit
def test_add_dicts_12():
    a = {1.11:2.12,2.12:3.13}
    result = op_init_jit(add_jit,a.values(),1.11)
    assert result == pytest.approx(2.12+3.13+1.11)

@ms.jit
def test_add_dicts_13():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = {tensor1:tensor2,tensor3:tensor4}
    result = op_noinit_jit(add_jit,a)
    assert result.asnumpy() == pytest.approx(1.11+3.13)

@ms.jit
def test_add_dicts_14():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = {tensor1:tensor2,tensor3:tensor4}
    result = op_noinit_jit(add_jit,a.keys())
    assert result.asnumpy() == pytest.approx(1.11+3.13)

@ms.jit
def test_add_dicts_15():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = {tensor1:tensor2,tensor3:tensor4}
    result = op_noinit_jit(add_jit,a.values())
    assert result.asnumpy() == pytest.approx(2.12+4.14)

@ms.jit
def test_add_dicts_16():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = {tensor1:tensor2,tensor3:tensor4}
    result = op_init_jit(add_jit,a,1.11)
    assert result.asnumpy() == pytest.approx(1.11+3.13+1.11)

@ms.jit
def test_add_dicts_17():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = {tensor1:tensor2,tensor3:tensor4}
    result = op_init_jit(add_jit,a.keys(),1.11)
    assert result.asnumpy() == pytest.approx(1.11+3.13+1.11)

@ms.jit
def test_add_dicts_18():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = {tensor1:tensor2,tensor3:tensor4}
    result = op_init_jit(add_jit,a.values(),1.11)
    assert result.asnumpy() == pytest.approx(2.12+4.14+1.11)

@ms.jit
def test_multiply_dicts_1():
    a = {1:2,2:3,3:4,4:5,5:6}
    result = op_noinit_jit(multiply_jit,a)
    assert result == 120

@ms.jit
def test_multiply_dicts_2():
    a = {1:2,2:3,3:4,4:5,5:6}
    result = op_noinit_jit(multiply_jit,a.keys())
    assert result == 120

@ms.jit
def test_multiply_dicts_3():
    a = {1:2,2:3,3:4,4:5,5:6}
    result = op_noinit_jit(multiply_jit,a.values())
    assert result == 720

@ms.jit
def test_multiply_dicts_4():
    a = {1:2,2:3,3:4,4:5,5:6}
    result = op_init_jit(multiply_jit,a,2)
    assert result == 240

@ms.jit
def test_multiply_dicts_5():
    a = {1:2,2:3,3:4,4:5,5:6}
    result = op_init_jit(multiply_jit,a.keys(),2)
    assert result == 240

@ms.jit
def test_multiply_dicts_6():
    a = {1:2,2:3,3:4,4:5,5:6}
    result = op_init_jit(multiply_jit,a.values(),2)
    assert result == 1440

@ms.jit
def test_multiply_dicts_7():
    a = {1.11:2.12,2.12:3.13}
    result = op_noinit_jit(multiply_jit,a)
    assert result == pytest.approx(1.11*2.12)

@ms.jit
def test_multiply_dicts_8():
    a = {1.11:2.12,2.12:3.13}
    result = op_noinit_jit(multiply_jit,a.keys())
    assert result == pytest.approx(1.11*2.12)

@ms.jit
def test_multiply_dicts_9():
    a = {1.11:2.12,2.12:3.13}
    result = op_noinit_jit(multiply_jit,a.values())
    assert result == pytest.approx(2.12*3.13)

@ms.jit
def test_multiply_dicts_10():
    a = {1.11:2.12,2.12:3.13}
    result = op_init_jit(multiply_jit,a,1.11)
    assert result == pytest.approx(1.11*2.12*1.11)

@ms.jit
def test_multiply_dicts_11():
    a = {1.11:2.12,2.12:3.13}
    result = op_init_jit(multiply_jit,a.keys(),1.11)
    assert result == pytest.approx(1.11*2.12*1.11)

@ms.jit
def test_multiply_dicts_12():
    a = {1.11:2.12,2.12:3.13}
    result = op_init_jit(multiply_jit,a.values(),1.11)
    assert result == pytest.approx(2.12*3.13*1.11)

@ms.jit
def test_multiply_dicts_13():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = {tensor1:tensor2,tensor3:tensor4}
    result = op_noinit_jit(multiply_jit,a)
    assert result.asnumpy() == pytest.approx(1.11*3.13)

@ms.jit
def test_multiply_dicts_14():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = {tensor1:tensor2,tensor3:tensor4}
    result = op_noinit_jit(multiply_jit,a.keys())
    assert result.asnumpy() == pytest.approx(1.11*3.13)

@ms.jit
def test_multiply_dicts_15():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = {tensor1:tensor2,tensor3:tensor4}
    result = op_noinit_jit(multiply_jit,a.values())
    assert result.asnumpy() == pytest.approx(2.12*4.14)

@ms.jit
def test_multiply_dicts_16():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = {tensor1:tensor2,tensor3:tensor4}
    result = op_init_jit(multiply_jit,a,1.11)
    assert result.asnumpy() == pytest.approx(1.11*3.13*1.11)

@ms.jit
def test_multiply_dicts_17():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = {tensor1:tensor2,tensor3:tensor4}
    result = op_init_jit(multiply_jit,a.keys(),1.11)
    assert result.asnumpy() == pytest.approx(1.11*3.13*1.11)

@ms.jit
def test_multiply_dicts_18():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = {tensor1:tensor2,tensor3:tensor4}
    result = op_init_jit(multiply_jit,a.values(),1.11)
    assert result.asnumpy() == pytest.approx(2.12*4.14*1.11)

@ms.jit
def test_sub_dicts_1():
    a = {1:2,2:3}
    result = op_noinit_jit(sub_jit,a)
    assert result == (1-2)

@ms.jit
def test_sub_dicts_2():
    a = {1:2,2:3}
    result = op_noinit_jit(sub_jit,a.keys())
    assert result == (1-2)

@ms.jit
def test_sub_dicts_3():
    a = {1:2,2:3}
    result = op_noinit_jit(sub_jit,a.values())
    assert result == (2-3)

@ms.jit
def test_sub_dicts_4():
    a = {1:2,2:3}
    result = op_init_jit(sub_jit,a,1)
    assert result == (1-2-1)

@ms.jit
def test_sub_dicts_5():
    a = {1:2,2:3}
    result = op_init_jit(sub_jit,a.keys(),1)
    assert result == (1-1-2)

@ms.jit
def test_sub_dicts_6():
    a = {1:2,2:3}
    result = op_init_jit(sub_jit,a.values(),1)
    assert result == (1-2-3)

@ms.jit
def test_sub_dicts_7():
    a = {1.11:2.12,2.12:3.13}
    result = op_noinit_jit(sub_jit,a)
    assert result == pytest.approx(1.11-2.12)

@ms.jit
def test_sub_dicts_8():
    a = {1.11:2.12,2.12:3.13}
    result = op_noinit_jit(sub_jit,a.keys())
    assert result == pytest.approx(1.11-2.12)

@ms.jit 
def test_sub_dicts_9():
    a = {1.11:2.12,2.12:3.13}
    result = op_noinit_jit(sub_jit,a.values())
    assert result == pytest.approx(2.12-3.13)

@ms.jit
def test_sub_dicts_10():
    a = {1.11:2.12,2.12:3.13}
    result = op_init_jit(sub_jit,a,1.11)
    assert result == pytest.approx(1.11-2.12-1.11)

@ms.jit
def test_sub_dicts_11():
    a = {1.11:2.12,2.12:3.13}
    result = op_init_jit(sub_jit,a.keys(),1.11)
    assert result == pytest.approx(1.11-2.12-1.11)

@ms.jit
def test_sub_dicts_12():
    a = {1.11:2.12,2.12:3.13}
    result = op_init_jit(sub_jit,a.values(),1.11)
    assert result == pytest.approx(1.11-2.12-3.13)


@ms.jit
def test_sub_dicts_13():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = {tensor1:tensor2,tensor3:tensor4}
    result = op_noinit_jit(sub_jit,a)
    assert result.asnumpy() == pytest.approx(1.11-3.13)

@ms.jit
def test_sub_dicts_14():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = {tensor1:tensor2,tensor3:tensor4}
    result = op_noinit_jit(sub_jit,a.keys())
    assert result.asnumpy() == pytest.approx(1.11-3.13)


@ms.jit
def test_sub_dicts_15():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = {tensor1:tensor2,tensor3:tensor4}
    result = op_noinit_jit(sub_jit,a.values())
    assert result.asnumpy() == pytest.approx(1.11-3.13)


@ms.jit
def test_sub_dicts_16():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = {tensor1:tensor2,tensor3:tensor4}
    result = op_init_jit(sub_jit,a,1.11)
    assert result.asnumpy() == pytest.approx(1.11-1.11-3.13)


@ms.jit
def test_sub_dicts_17():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = {tensor1:tensor2,tensor3:tensor4}
    result = op_init_jit(sub_jit,a.keys(),1.11)
    assert result.asnumpy() == pytest.approx(1.11-1.11-3.13)


@ms.jit
def test_sub_dicts_18():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)
    a = {tensor1:tensor2,tensor3:tensor4}
    result = op_init_jit(sub_jit,a.values(),1.11)
    assert result.asnumpy() == pytest.approx(1.11-2.12-4.14)