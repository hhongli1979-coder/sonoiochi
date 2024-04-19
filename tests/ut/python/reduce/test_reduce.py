import mindspore as ms
from mindspore.ops import composite as C
from mindspore import context
from functools import reduce
import numpy as np
import pytest

context.set_context(mode=context.GRAPH_MODE)
reduce_ms = C.reduce

@ms.jit
def add_jit(x,y):
    return x+y


def add(x,y):
    return x+y

@ms.jit 
def multiply_jit(x,y):
    return x*y


def multiply(x,y):
    return x*y

@ms.jit
def sub_jit(x,y):
    return x-y


def sub(x,y):
    return x-y

@ms.jit
def op_noinit_jit(op,x):
    return reduce_ms(op,x)


def op_noinit(op,x):
    return reduce(op,x)

@ms.jit
def op_init_jit(op,x,init):
    return reduce_ms(op,x,init)


def op_init(op,x,init):
    return reduce(op,x,init)


def test_add_tuples():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)

    tensor5 = ms.Tensor([1.11,1.12],ms.float64)
    tesnor6 = ms.Tensor([2.12,2.13],ms.float64)

    a = (1,2,3,4,5)
    result1 = op_noinit(add,a)
    result2 = op_noinit_jit(add_jit,a)
    assert result1 == result2
    result1 = op_init(add,a,1)
    result2 = op_init_jit(add_jit,a,1)
    assert result1 == result2

    a = (1.11,2.12,3.13,4.14)
    result1 = op_noinit(add,a)
    a = (tensor1,tensor2,tensor3,tensor4)
    result2 = op_noinit_jit(add_jit,a)
    assert result1 == result2.asnumpy()

    a = (1.11,2.12,3.13,4.14)
    result1 = op_init(add,a,1.11)
    print(result1)
    a = (tensor1,tensor2,tensor3,tensor4)
    result2 = op_init_jit(add_jit,a,ms.Tensor([1.11],ms.float64))
    assert result1 == result2.asnumpy()

    a = ([1,2],[2,3],[3,4])
    result1 = op_noinit(add,a)
    result2 = op_noinit_jit(add_jit,a)
    assert result1 == result2
    result1 = op_init(add,a,[1,1])
    result2 = op_init_jit(add_jit,a,[1,1])
    assert result1 == result2

    a = ((1,2),(2,3),(3,4))
    result1 = op_noinit(add,a)
    result2 = op_noinit_jit(add_jit,a)
    assert result1 == result2
    result1 = op_init(add,a,(1,1))
    result2 = op_init_jit(add_jit,a,(1,1))
    assert result1 == result2

    a = ((1.1,2.1),(2.1,3.1),(3.1,4.1))
    result1 = op_noinit(add,a)
    result2 = op_noinit_jit(add_jit,a)
    assert result1 == result2
    result1 = op_init(add,a,(1.1,1.1))
    result2 = op_init_jit(add_jit,a,(1.1,1.1))
    assert result1 == result2

    a = ([1.1,2.1],[2.1,3.1],[3.1,4.1])
    result1 = op_noinit(add,a)
    result2 = op_noinit_jit(add_jit,a)
    assert result1 == result2
    result1 = op_init(add,a,[1.1,1.1])
    result2 = op_init_jit(add_jit,a,[1.1,1.1])
    assert result1 == result2


def test_multiply_tuples():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)

    a = (1,2,3,4,5)
    result1 = op_noinit(multiply,a)
    result2 = op_noinit_jit(multiply_jit,a)
    assert result1 == result2
    result1 = op_init(multiply,a,2)
    result2 = op_init_jit(multiply_jit,a,2)
    assert result1 == result2

    a = (1.11,2.12,3.13,4.14)
    result1 = op_noinit(multiply,a)
    a = (tensor1,tensor2,tensor3,tensor4)
    result2 = op_noinit_jit(multiply_jit,a)
    assert result1 == result2.asnumpy()

    a = (1.11,2.12,3.13,4.14)
    result1 = op_init(multiply,a,1.11)
    a = (tensor1,tensor2,tensor3,tensor4)
    result2 = op_init_jit(multiply_jit,a,ms.Tensor([1.11],ms.float64))
    assert result1 == result2.asnumpy()


def test_sub_tuples():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)

    a = (1,2,3,4,5)
    result1 = op_noinit(sub,a)
    result2 = op_noinit_jit(sub_jit,a)
    assert result1 == result2
    result1 = op_init(sub,a,2)
    result2 = op_init_jit(sub_jit,a,2)
    assert result1 == result2

    a = (1.11,2.12,3.13,4.14)
    result1 = op_noinit(sub,a)
    a = (tensor1,tensor2,tensor3,tensor4)
    result2 = op_noinit_jit(sub_jit,a)
    assert result1 == result2.asnumpy()
    a = (1.11,2.12,3.13,4.14)
    result1 = op_init(sub,a,1.11)
    a = (tensor1,tensor2,tensor3,tensor4)
    result2 = op_init_jit(sub_jit,a,ms.Tensor([1.11],ms.float64))
    assert result1 == result2.asnumpy()


def test_empty_tuples():
    empty_tuple = ()
    assert op_init(add, empty_tuple, 1) == 1  
    assert op_init_jit(add_jit, empty_tuple, ms.Tensor([1], ms.float64)).asnumpy() == 1 


def test_single_element_tuples():
    single_tuple = (41,)
    tensor_single = ms.Tensor([41], ms.float64)
    assert op_noinit(add, single_tuple) == 41
    assert op_noinit_jit(add_jit, (tensor_single,)).asnumpy() == 41

    assert op_init(add, single_tuple, 1) == 42
    assert op_init_jit(add_jit, (tensor_single,), ms.Tensor([1], ms.float64)).asnumpy() == 42

    single_tuple = (41.1,)
    tensor_single = ms.Tensor([41.1], ms.float64)
    assert op_noinit(add, single_tuple) == 41.1
    assert op_noinit_jit(add_jit, (tensor_single,)).asnumpy() == 41.1

    assert op_init(add, single_tuple, 1.1) == 42.2
    assert op_init_jit(add_jit, (tensor_single,), ms.Tensor([1.1], ms.float64)).asnumpy() == 42.2


def test_add_lists():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)

    tensor5 = ms.Tensor([1.11,1.12],ms.float64)
    tesnor6 = ms.Tensor([2.12,2.13],ms.float64)

    a = [1,2,3,4,5]
    result1 = op_noinit(add,a)
    result2 = op_noinit_jit(add_jit,a)
    assert result1 == result2
    result1 = op_init(add,a,1)
    result2 = op_init_jit(add_jit,a,1)
    assert result1 == result2

    a = [1.11,2.12,3.13,4.14]
    result1 = op_noinit(add,a)
    a = (tensor1,tensor2,tensor3,tensor4)
    result2 = op_noinit_jit(add_jit,a)
    assert result1 == result2.asnumpy()

    a = [1.11,2.12,3.13,4.14]
    result1 = op_init(add,a,1.11)
    print(result1)
    a = (tensor1,tensor2,tensor3,tensor4)
    result2 = op_init_jit(add_jit,a,ms.Tensor([1.11],ms.float64))
    assert result1 == result2.asnumpy()

    a =[[1,2],[2,3],[3,4]]
    result1 = op_noinit(add,a)
    result2 = op_noinit_jit(add_jit,a)
    assert result1 == result2
    result1 = op_init(add,a,[1,1])
    result2 = op_init_jit(add_jit,a,[1,1])
    assert result1 == result2

    a = [(1,2),(2,3),(3,4)]
    result1 = op_noinit(add,a)
    result2 = op_noinit_jit(add_jit,a)
    assert result1 == result2
    result1 = op_init(add,a,(1,1))
    result2 = op_init_jit(add_jit,a,(1,1))
    assert result1 == result2

    a = [(1.1,2.1),(2.1,3.1),(3.1,4.1)]
    result1 = op_noinit(add,a)
    result2 = op_noinit_jit(add_jit,a)
    assert result1 == result2
    result1 = op_init(add,a,(1.1,1.1))
    result2 = op_init_jit(add_jit,a,(1.1,1.1))
    assert result1 == result2

    a = [[1.1,2.1],[2.1,3.1],[3.1,4.1]]
    result1 = op_noinit(add,a)
    result2 = op_noinit_jit(add_jit,a)
    assert result1 == result2
    result1 = op_init(add,a,[1.1,1.1])
    result2 = op_init_jit(add_jit,a,[1.1,1.1])
    assert result1 == result2


def test_multiply_lists():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)

    a = [1,2,3,4,5]
    result1 = op_noinit(multiply,a)
    result2 = op_noinit_jit(multiply_jit,a)
    assert result1 == result2
    result1 = op_init(multiply,a,2)
    result2 = op_init_jit(multiply_jit,a,2)
    assert result1 == result2

    a = [1.11,2.12,3.13,4.14]
    result1 = op_noinit(multiply,a)
    a = [tensor1,tensor2,tensor3,tensor4]
    result2 = op_noinit_jit(multiply_jit,a)
    assert result1 == result2.asnumpy()

    a = [1.11,2.12,3.13,4.14]
    result1 = op_init(multiply,a,1.11)
    a = [tensor1,tensor2,tensor3,tensor4]
    result2 = op_init_jit(multiply_jit,a,ms.Tensor([1.11],ms.float64))
    assert result1 == result2.asnumpy()


def test_sub_lists():
    tensor1 = ms.Tensor([1.11],ms.float64)
    tensor2 = ms.Tensor([2.12],ms.float64)
    tensor3 = ms.Tensor([3.13],ms.float64)
    tensor4 = ms.Tensor([4.14],ms.float64)

    a = [1,2,3,4,5]
    result1 = op_noinit(sub,a)
    result2 = op_noinit_jit(sub_jit,a)
    assert result1 == result2
    result1 = op_init(sub,a,2)
    result2 = op_init_jit(sub_jit,a,2)
    assert result1 == result2

    a = [1.11,2.12,3.13,4.14]
    result1 = op_noinit(sub,a)
    a = (tensor1,tensor2,tensor3,tensor4)
    result2 = op_noinit_jit(sub_jit,a)
    assert result1 == result2.asnumpy()
    
    a = [1.11,2.12,3.13,4.14]
    result1 = op_init(sub,a,1.11)
    a = (tensor1,tensor2,tensor3,tensor4)
    result2 = op_init_jit(sub_jit,a,ms.Tensor([1.11],ms.float64))
    assert result1 == result2.asnumpy()


def test_empty_lists():
    empty_list = []

    assert op_init(add, empty_list, 1) == 1 
    assert op_init_jit(add_jit, empty_list, ms.Tensor([1], ms.float64)).asnumpy() == 1 #如果tuple为空，初始值为1也可以，这种情况需要单独做判断


def test_single_element_lists():
    single_list = [41,]
    tensor_single = ms.Tensor([41], ms.float64)
    assert op_noinit(add, single_list) == 41
    assert op_noinit_jit(add_jit, [tensor_single,]).asnumpy() == 41

    assert op_init(add, single_list, 1) == 42
    assert op_init_jit(add_jit, [tensor_single,], ms.Tensor([1], ms.float64)).asnumpy() == 42

    single_list = [41.1,]
    tensor_single = ms.Tensor([41.1], ms.float64)
    assert op_noinit(add, single_list) == 41.1
    assert op_noinit_jit(add_jit, [tensor_single,]).asnumpy() == 41.1

    assert op_init(add, single_list, 1.1) == 42.2
    assert op_init_jit(add_jit, [tensor_single,], ms.Tensor([1.1], ms.float64)).asnumpy() == 42.2