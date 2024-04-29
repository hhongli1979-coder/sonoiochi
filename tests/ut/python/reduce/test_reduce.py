import pytest
import mindspore as ms
from mindspore.ops import composite as C


reduce_ms = C.reduce


@ms.jit
def add_jit(x, y):
    return x + y


@ms.jit
def multiply_jit(x, y):
    return x * y


@ms.jit
def sub_jit(x, y):
    return x - y


@ms.jit
def op_noinit_jit(op, x):
    return reduce_ms(op, x)


@ms.jit
def op_init_jit(op, x, init):
    return reduce_ms(op, x, init)


def test_add_tuples_1():
    """
    Feature: Reduce operation with add_jit function on tuple inputs
    Description: Apply the add_jit operation to reduce a tuple
    Expectation: success and the result is the addition of tuple, leading to an integer result
    """
    a = (1, 2, 3, 4, 5)
    result = op_noinit_jit(add_jit, a)
    assert result == 15


def test_add_tuples_2():
    """
    Feature: Reduce operation with add_jit function on tuple inputs with an initial value
    Description: Apply the add_jit operation to reduce a tuple with an initial value of 1
    Expectation: success and the result is the addition of tuple elements starting with initial value,
                 leading to the result 16
    """
    a = (1, 2, 3, 4, 5)
    result = op_init_jit(add_jit, a, 1)
    assert result == 16


def test_add_tuples_3():
    """
    Feature: Reduce operation with add_jit function on float tuple inputs without an initial value
    Description: Apply the add_jit operation to reduce a tuple of floats
    Expectation: success and result approximately equals 10.5
    """
    a = (1.11, 2.12, 3.13, 4.14)
    result = op_noinit_jit(add_jit, a)
    assert result == pytest.approx(10.5)


def test_add_tuples_4():
    """
    Feature: Reduce operation with add_jit function on Tensor tuple inputs
    Description: Apply the add_jit operation to reduce a tuple of Tensors
    Expectation: success and the result's numpy representation approximately equals 10.5
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = (tensor1, tensor2, tensor3, tensor4)
    result = op_noinit_jit(add_jit, a)
    assert result.asnumpy() == pytest.approx(10.5)


def test_add_tuples_5():
    """
    Feature: Reduce operation with add_jit function on float tuple inputs with initial value
    Description: Apply the add_jit operation to reduce a tuple of floats with an initial value of 1.11
    Expectation: success and result approximately equals 11.61
    """
    a = (1.11, 2.12, 3.13, 4.14)
    result = op_init_jit(add_jit, a, 1.11)
    assert result == pytest.approx(11.61)


def test_add_tuples_6():
    """
    Feature: Reduce operation with add_jit function on Tensor tuple inputs with Tensor initial value
    Description: Apply the add_jit operation to reduce a tuple of Tensors with a Tensor initial value
    Expectation: success and the result's numpy representation approximately equals 11.61
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = (tensor1, tensor2, tensor3, tensor4)
    result = op_init_jit(add_jit, a, ms.Tensor([1.11], ms.float64))
    assert result.asnumpy() == pytest.approx(11.61)


def test_add_tuples_7():
    """
    Feature: Reduce operation with add_jit function on list inputs without initial value
    Description: Applying the add_jit operation to reduce a list of lists
    Expectation: success and result equals combined list [1,2,2,3,3,4]
    """
    a = ([1, 2], [2, 3], [3, 4])
    result = op_noinit_jit(add_jit, a)
    assert result == [1, 2, 2, 3, 3, 4]


def test_add_tuples_8():
    """
    Feature: Reduce operation with add_jit function on list inputs with initial list
    Description: Apply the add_jit operation to reduce a list of lists with an initial list [1,1]
    Expectation: success and resulted combined list equals [1,1,1,2,2,3,3,4]
    """
    a = ([1, 2], [2, 3], [3, 4])
    result = op_init_jit(add_jit, a, [1, 1])
    assert result == [1, 1, 1, 2, 2, 3, 3, 4]


def test_add_tuples_9():
    """
    Feature: Reduce operation with add_jit function on tuple inputs with tuples as elements, no initial value
    Description: Apply the add_jit operation to reduce a tuple of tuples
    Expectation: success and the result matches the combined tuple (1,2,2,3,3,4)
    """
    a = ((1, 2), (2, 3), (3, 4))
    result = op_noinit_jit(add_jit, a)
    assert result == (1, 2, 2, 3, 3, 4)


def test_add_tuples_10():
    """
    Feature: Reduce operation with add_jit function on tuple inputs with an initial tuple
    Description: Apply the add_jit operation to reduce a tuple of tuples with an initial value tuple (1,1)
    Expectation: success and resulted combined tuple equals (1,1,1,2,2,3,3,4)
    """
    a = ((1, 2), (2, 3), (3, 4))
    result = op_init_jit(add_jit, a, (1, 1))
    assert result == (1, 1, 1, 2, 2, 3, 3, 4)


def test_add_tuples_11():
    """
    Feature: Reduce operation with add_jit function on tuple of tuples without an initial value
    Description: Apply the add_jit operation to reduce a tuple of tuples without an initial value
    Expectation: success and the result is the concatenation of tuple elements,
                 leading to the result (1.1,2.1,2.1,3.1,3.1,4.1)
    """
    a = ((1.1, 2.1), (2.1, 3.1), (3.1, 4.1))
    result = op_noinit_jit(add_jit, a)
    assert result == (1.1, 2.1, 2.1, 3.1, 3.1, 4.1)


def test_add_tuples_12():
    """
    Feature: Reduce operation with add_jit function on tuple of tuples with an initial tuple
    Description: Apply the add_jit operation to reduce a tuple of tuples with an initial value tuple (1.1, 1.1)
    Expectation: success and the result is the concatenation of tuple elements starting with initial value,
                 leading to the result (1.1,1.1,1.1,2.1,2.1,3.1,3.1,4.1)
    """
    a = ((1.1, 2.1), (2.1, 3.1), (3.1, 4.1))
    result = op_init_jit(add_jit, a, (1.1, 1.1))
    assert result == (1.1, 1.1, 1.1, 2.1, 2.1, 3.1, 3.1, 4.1)


def test_add_tuples_13():
    """
    Feature: Reduce operation with add_jit function on list of lists without an initial value
    Description: Apply the add_jit operation to reduce a list of lists without an initial value
    Expectation: success and the result is the concatenation of list elements,
                 leading to the result [1.1,2.1,2.1,3.1,3.1,4.1]
    """
    a = ([1.1, 2.1], [2.1, 3.1], [3.1, 4.1])
    result = op_noinit_jit(add_jit, a)
    assert result == [1.1, 2.1, 2.1, 3.1, 3.1, 4.1]


def test_add_tuples_14():
    """
    Feature: Reduce operation with add_jit function on list of lists with an initial list
    Description: Apply the add_jit operation to reduce a list of lists with an initial list [1.1, 1.1]
    Expectation: success and the result is the concatenation of list elements starting with initial value,
                 leading to the result [1.1,1.1,1.1,2.1,2.1,3.1,3.1,4.1]
    """
    a = ([1.1, 2.1], [2.1, 3.1], [3.1, 4.1])
    result = op_init_jit(add_jit, a, [1.1, 1.1])
    assert result == [1.1, 1.1, 1.1, 2.1, 2.1, 3.1, 3.1, 4.1]


def test_multiply_tuples_1():
    """
    Feature: Multiply operation with multiply_jit function on a tuple without an initial value
    Description: Apply the multiply_jit operation to multiply the elements of a tuple
    Expectation: success and the result is the product of tuple elements, leading to the result 120
    """
    a = (1, 2, 3, 4, 5)
    result = op_noinit_jit(multiply_jit, a)
    assert result == 120


def test_multiply_tuples_2():
    """
    Feature: Multiply operation with multiply_jit function on a tuple with an initial value
    Description: Apply the multiply_jit operation to multiply the elements of a tuple starting with an initial value 2
    Expectation: success and the result is twice the product of tuple elements, leading to the result 240
    """
    a = (1, 2, 3, 4, 5)
    result = op_init_jit(multiply_jit, a, 2)
    assert result == 240


def test_multiply_tuples_3():
    """
    Feature: Multiply operation with multiply_jit function on a tuple of floating-point numbers without an initial value
    Description: Apply the multiply_jit operation to multiply the elements of a tuple of floats
    Expectation: success and the result is approximately the product of the tuple's elements
    """
    a = (1.11, 2.12, 3.13, 4.14)
    result = op_noinit_jit(multiply_jit, a)
    assert result == pytest.approx(1.11 * 2.12 * 3.13 * 4.14)


def test_multiply_tuples_4():
    """
    Feature: Multiply operation with multiply_jit function on a tuple of floating-point numbers with an initial value
    Description: Apply the multiply_jit operation to multiply the elements of a tuple of floats starting with
                 an initial value 1.11
    Expectation: success and the result is approximately 1.11 times the product of the tuple's elements
    """
    a = (1.11, 2.12, 3.13, 4.14)
    result = op_init_jit(multiply_jit, a, 1.11)
    assert result == pytest.approx(1.11 * 2.12 * 3.13 * 4.14 * 1.11)


def test_sub_tuples_1():
    """
    Feature: Subtract operation with sub_jit function on a tuple without an initial value
    Description: Apply the sub_jit operation to subtract the second element from the first in a tuple
    Expectation: success and the result is the difference between the elements, leading to the result -1
    """
    a = (1, 2)
    result = op_noinit_jit(sub_jit, a)
    assert result == (1 - 2)


def test_sub_tuples_2():
    """
    Feature: Subtract operation with sub_jit function on a tuple of floating-point numbers without an initial value
    Description: Apply the sub_jit operation to subtract the second element from the first in a tuple of floats
    Expectation: success and the result is approximately the difference between the elements
    """
    a = (1.1, 2.1)
    result = op_noinit_jit(sub_jit, a)
    assert result == pytest.approx((1.1 - 2.1))


def test_sub_tuples_3():
    """
    Feature: Subtract operation with sub_jit function on a tuple with an initial value
    Description: Apply the sub_jit operation to subtract the elements of a tuple from an initial value 1, sequentially
    Expectation: success and the result is 1 subtracted by each element of the tuple consecutively,
                 leading to the result -4
    """
    a = (2, 3)
    result = op_init_jit(sub_jit, a, 1)
    assert result == ((1 - 2) - 3)


def test_sub_tuples_4():
    """
    Feature: Subtract operation with sub_jit function on a tuple of floating-point numbers with an initial value
    Description: Apply the sub_jit operation to subtract the elements of a tuple of floats from an initial value 1.1
    Expectation: success and the result is approximately 1.1 subtracted by each element of the tuple consecutively
    """
    a = (2.1, 3.1)
    result = op_init_jit(sub_jit, a, 1.1)
    assert result == pytest.approx(((1.1 - 2.1) - 3.1))


def test_sub_tuples_5():
    """
    Feature: Subtract operation with sub_jit function on a tuple of tensors without an initial value
    Description: Apply the sub_jit operation to subtract tensor elements in a tuple
    Expectation: success and the result is approximately the difference between the tensor elements
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    result = op_noinit_jit(sub_jit, (tensor1, tensor2))
    assert result.asnumpy() == pytest.approx((1.11 - 2.12))


def test_sub_tuples_6():
    """
    Feature: Subtract operation with sub_jit function on a tuple of tensors with an initial tensor value
    Description: Apply the sub_jit operation to subtract tensor elements in a tuple from an initial tensor value
    Expectation: success and the result is approximately the sequential subtraction result
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    result = op_init_jit(sub_jit, (tensor1, tensor2), ms.Tensor([1.11], ms.float64))
    assert result.asnumpy() == pytest.approx((1.11 - 2.12) - 1.11)


def test_empty_tuples():
    """
    Feature: Add operation with add_jit function on an empty tuple with an initial value
    Description: Apply the add_jit operation to an empty tuple starting with an initial value 1
    Expectation: success and the result equals the initial value
    """
    empty_tuple = ()
    result = op_init_jit(add_jit, empty_tuple, 1)
    assert result == 1


def test_single_element_tuples1():
    """
    Feature: Add operation with add_jit function on a single-element tuple without modifying the element
    Description: Apply the add_jit operation to a single-element tuple without an additional initial value
    Expectation: success and the result equals the single element in the tuple
    """
    single_tuple = (41,)
    result = op_noinit_jit(add_jit, single_tuple)
    assert result == 41


def test_single_element_tuples2():
    """
    Feature: Add operation with add_jit function on a single-element tensor without modifying the element
    Description: Apply the add_jit operation to a single-element tensor wrapped in a tuple
                 without an additional initial value
    Expectation: success and the result equals the single tensor's value
    """
    tensor_single = ms.Tensor([41], ms.float64)
    result = op_noinit_jit(add_jit, (tensor_single,))
    assert result == 41


def test_single_element_tuples3():
    """
    Feature: Add operation with add_jit function on a single-element tuple/tensor with an initial value
    Description: Apply the add_jit operation to a single-element tuple/tensor starting
                 with an initial value 1 or tensor value [1], sequentially
    Expectation: success and the result equals 42 for both tuple and tensor operations
    """
    single_tuple = (41,)
    assert op_init_jit(add_jit, single_tuple, 1) == 42
    tensor_single = ms.Tensor([41], ms.float64)
    assert op_init_jit(add_jit, (tensor_single,), ms.Tensor([1], ms.float64)).asnumpy() == 42


def test_single_element_tuples4():
    """
    Feature: Add operation with add_jit function on a single-element floating-point tensor
             without modifying the element
    Description: Apply the add_jit operation to a single-element floating-point tensor wrapped in a tuple
                 without an additional initial value
    Expectation: success and the result equals the single tensor's floating-point value
    """
    tensor_single = ms.Tensor([41.1], ms.float64)
    assert op_noinit_jit(add_jit, (tensor_single,)).asnumpy() == 41.1


def test_single_element_tuples5():
    """
    Feature: Add operation with add_jit function on a single-element floating-point tensor
             with a floating-point initial tensor value
    Description: Apply the add_jit operation to a single-element floating-point tensor wrapped
                 in a tuple starting with an initial tensor value [1.1]
    Expectation: success and the result approximately equals the sum of the tensor's value and the initial value
    """
    tensor_single = ms.Tensor([41.1], ms.float64)
    result = op_init_jit(add_jit, (tensor_single,), ms.Tensor([1.1], ms.float64)).asnumpy()
    assert result == pytest.approx(42.2)


def test_add_lists_1():
    """
    Feature: Add operation with add_jit function on a list of integers
    Description: Apply the add_jit operation to sum the elements of a list
    Expectation: success and the result is the sum of list elements, leading to the result 15
    """
    a = [1, 2, 3, 4, 5]
    result = op_noinit_jit(add_jit, a)
    assert result == 15


def test_add_lists_2():
    """
    Feature: Add operation with add_jit function on a list of integers with an initial value
    Description: Apply the add_jit operation to sum the elements of a list starting with an initial value 1
    Expectation: success and the result is the sum of list elements plus the initial value, leading to the result 16
    """
    a = [1, 2, 3, 4, 5]
    result = op_init_jit(add_jit, a, 1)
    assert result == 16


def test_add_lists_3():
    """
    Feature: Add operation with add_jit function on a list of floating-point numbers
    Description: Apply the add_jit operation to sum the elements of a list of floats
    Expectation: success and the result is approximately the sum of list elements
    """
    a = [1.11, 2.12, 3.13, 4.14]
    result = op_noinit_jit(add_jit, a)
    assert result == pytest.approx(10.5)


def test_add_lists_4():
    """
    Feature: Add operation with add_jit function on a list of tensors
    Description: Apply the add_jit operation to sum the elements of a list of tensors
    Expectation: success and the result is approximately the sum of tensor elements
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = [tensor1, tensor2, tensor3, tensor4]
    result = op_noinit_jit(add_jit, a)
    assert result.asnumpy() == pytest.approx(10.5)


def test_add_lists_5():
    """
    Feature: Add operation with add_jit function on a list of floating-point numbers with an initial value
    Description: Apply the add_jit operation to sum the elements of a list of floats starting with an initial value 1.11
    Expectation: success and the result is approximately the sum of list elements plus the initial value
    """
    a = [1.11, 2.12, 3.13, 4.14]
    result = op_init_jit(add_jit, a, 1.11)
    assert result == pytest.approx(11.61)


def test_add_lists_6():
    """
    Feature: Add operation with add_jit function on a list of tensors with an initial tensor value
    Description: Apply the add_jit operation to sum the elements of a list of tensors starting
                 with an initial tensor value [1.11]
    Expectation: success and the result is approximately the sum of tensor elements plus the initial tensor value
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = [tensor1, tensor2, tensor3, tensor4]
    result = op_init_jit(add_jit, a, ms.Tensor([1.11], ms.float64))
    assert result.asnumpy() == pytest.approx(11.61)


def test_add_lists_7():
    """
    Feature: Add operation with add_jit function on a nested list
    Description: Apply the add_jit operation to flatten and then sum the elements of a nested list
    Expectation: success and the result is the concatenated list elements
    """
    a = [[1, 2], [2, 3], [3, 4]]
    result = op_noinit_jit(add_jit, a)
    assert result == [1, 2, 2, 3, 3, 4]


def test_add_lists_8():
    """
    Feature: Add operation with add_jit function on a nested list with an initial list
    Description: Apply the add_jit operation to flatten and then sum the elements of a nested list,
                 starting with an initial list [1, 1]
    Expectation: success and the result is the initial list concatenated with the flattened nested list elements
    """
    a = [[1, 2], [2, 3], [3, 4]]
    result = op_init_jit(add_jit, a, [1, 1])
    assert result == [1, 1, 1, 2, 2, 3, 3, 4]


def test_add_lists_9():
    """
    Feature: Add operation with add_jit function on a tuple list
    Description: Apply the add_jit operation to concatenate and then sum the elements of a tuple list
    Expectation: success and the result is the concatenated tuple elements
    """
    a = [(1, 2), (2, 3), (3, 4)]
    result = op_noinit_jit(add_jit, a)
    assert result == (1, 2, 2, 3, 3, 4)


def test_add_lists_10():
    """
    Feature: Add operation with add_jit function on a tuple list with an initial tuple
    Description: Apply the add_jit operation to concatenate and then sum the elements of a tuple list,
                 starting with an initial tuple (1, 1)
    Expectation: success and the result is the initial tuple concatenated with the tuple list elements
    """
    a = [(1, 2), (2, 3), (3, 4)]
    result = op_init_jit(add_jit, a, (1, 1))
    assert result == (1, 1, 1, 2, 2, 3, 3, 4)


def test_add_lists_11():
    """
    Feature: Add operation with add_jit function on a tuple list of floating-point numbers
    Description: Apply the add_jit operation to concatenate and then sum the elements of a tuple list of floats
    Expectation: success and the result is the concatenated tuple elements
    """
    a = [(1.1, 2.1), (2.1, 3.1), (3.1, 4.1)]
    result = op_noinit_jit(add_jit, a)
    assert result == (1.1, 2.1, 2.1, 3.1, 3.1, 4.1)


def test_add_lists_12():
    """
    Feature: Add operation with add_jit function on a tuple list of floating-point numbers with an initial tuple
    Description: Apply the add_jit operation to concatenate and then sum the elements of a tuple list of floats,
                 starting with an initial tuple (1.1, 1.1)
    Expectation: success and the result is the initial tuple concatenated with the tuple list elements
    """
    a = [(1.1, 2.1), (2.1, 3.1), (3.1, 4.1)]
    result = op_init_jit(add_jit, a, (1.1, 1.1))
    assert result == (1.1, 1.1, 1.1, 2.1, 2.1, 3.1, 3.1, 4.1)


def test_add_lists_13():
    """
    Feature: Add operation with add_jit function on a nested list of floating-point numbers
    Description: Apply the add_jit operation to flatten and then sum the elements of a nested list of floats
    Expectation: success and the result is the concatenated list elements
    """
    a = [[1.1, 2.1], [2.1, 3.1], [3.1, 4.1]]
    result = op_noinit_jit(add_jit, a)
    assert result == [1.1, 2.1, 2.1, 3.1, 3.1, 4.1]


def test_add_lists_14():
    """
    Feature: Add operation with add_jit function on a nested list of floating-point numbers with an initial list
    Description: Apply the add_jit operation to flatten and then sum the elements of a nested list of floats,
                 starting with an initial list [1.1, 1.1]
    Expectation: success and the result is the initial list concatenated with the flattened nested list elements
    """
    a = [[1.1, 2.1], [2.1, 3.1], [3.1, 4.1]]
    result = op_init_jit(add_jit, a, [1.1, 1.1])
    assert result == [1.1, 1.1, 1.1, 2.1, 2.1, 3.1, 3.1, 4.1]


def test_multiply_lists_1():
    """
    Feature: Multiply operation with multiply_jit function on a list of integers
    Description: Apply the multiply_jit operation to multiply the elements of a list
    Expectation: success and the result is the product of list elements, leading to the result 120
    """
    a = [1, 2, 3, 4, 5]
    result = op_noinit_jit(multiply_jit, a)
    assert result == 120


def test_multiply_lists_2():
    """
    Feature: Multiply operation with multiply_jit function on a list of integers with an initial value
    Description: Apply the multiply_jit operation to multiply the elements of a list starting with an initial value 2
    Expectation: success and the result is twice the product of list elements, leading to the result 240
    """
    a = [1, 2, 3, 4, 5]
    result = op_init_jit(multiply_jit, a, 2)
    assert result == 240


def test_multiply_lists_3():
    """
    Feature: Multiply operation with multiply_jit function on a list of floating-point numbers
    Description: Apply the multiply_jit operation to multiply the elements of a list of floats
    Expectation: success and the result is approximately the product of list elements
    """
    a = [1.11, 2.12, 3.13, 4.14]
    result = op_noinit_jit(multiply_jit, a)
    assert result == pytest.approx(1.11 * 2.12 * 3.13 * 4.14)


def test_multiply_lists_4():
    """
    Feature: Multiply operation with multiply_jit function on a list of floating-point numbers with an initial value
    Description: Apply the multiply_jit operation to multiply the elements of a list of floats starting
                 with an initial value 1.11
    Expectation: success and the result is approximately 1.11 times the product of list elements
    """
    a = [1.11, 2.12, 3.13, 4.14]
    result = op_init_jit(multiply_jit, a, 1.11)
    assert result == pytest.approx(1.11 * 2.12 * 3.13 * 4.14 * 1.11)


def test_multiply_lists_5():
    """
    Feature: Multiply operation with multiply_jit function on a list of tensors
    Description: Apply the multiply_jit operation to multiply the values contained in tensors wrapped in a list
    Expectation: success and the result is approximately the product of the tensor values
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = [tensor1, tensor2, tensor3, tensor4]
    result = op_noinit_jit(multiply_jit, a)
    assert result.asnumpy() == pytest.approx(1.11 * 2.12 * 3.13 * 4.14)


def test_multiply_lists_6():
    """
    Feature: Multiply operation with multiply_jit function on a list of tensors with an initial tensor value
    Description: Apply the multiply_jit operation to multiply the values contained in tensors wrapped in a list,
                 starting with an initial tensor value [1.11]
    Expectation: success and the result is approximately the product of the tensor values multiplied
                 by the initial tensor value
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = [tensor1, tensor2, tensor3, tensor4]
    result = op_init_jit(multiply_jit, a, ms.Tensor([1.11], ms.float64))
    assert result.asnumpy() == pytest.approx(1.11 * 2.12 * 3.13 * 4.14 * 1.11)


def test_sub_lists_1():
    """
    Feature: Subtract operation with sub_jit function on a list of integers
    Description: Apply the sub_jit operation to subtract elements of a list, without an initial value
    Expectation: success and the result is the difference between the elements of the list
    """
    a = [1, 2]
    result = op_noinit_jit(sub_jit, a)
    assert result == (1 - 2)


def test_sub_lists_2():
    """
    Feature: Subtract operation with sub_jit function on a list of floating-point numbers
    Description: Apply the sub_jit operation to subtract elements of a list of floats, without an initial value
    Expectation: success and the result is approximately the difference between the elements of the list
    """
    a = [1.1, 2.1]
    result = op_noinit_jit(sub_jit, a)
    assert result == pytest.approx((1.1 - 2.1))


def test_sub_lists_3():
    """
    Feature: Subtract operation with sub_jit function on a list of integers with an initial value
    Description: Apply the sub_jit operation to subtract elements of a list from an initial value 1, sequentially
    Expectation: success and the result is the sequential subtraction result
    """
    a = [2, 3]
    result = op_init_jit(sub_jit, a, 1)
    assert result == ((1 - 2) - 3)


def test_sub_lists_4():
    """
    Feature: Subtract operation with sub_jit function on a list of floating-point numbers with an initial value
    Description: Apply the sub_jit operation to subtract elements of a list of floats from an initial value 1.1
    Expectation: success and the result is approximately the sequential subtraction result
    """
    a = [2.1, 3.1]
    result = op_init_jit(sub_jit, a, 1.1)
    assert result == pytest.approx(((1.1 - 2.1) - 3.1))


def test_sub_lists_5():
    """
    Feature: Subtract operation with sub_jit function on a list of tensors without an initial value
    Description: Apply the sub_jit operation to subtract tensor elements in a list
    Expectation: success and the result is approximately the difference between the tensor elements
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    result = op_noinit_jit(sub_jit, [tensor1, tensor2])
    assert result.asnumpy() == pytest.approx((1.11 - 2.12))


def test_sub_lists_6():
    """
    Feature: Subtract operation with sub_jit function on a list of tensors with an initial tensor value
    Description: Apply the sub_jit operation to subtract tensor elements in a list from an initial tensor value [1.11]
    Expectation: success and the result is approximately the sequential subtraction result
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    result = op_init_jit(sub_jit, [tensor1, tensor2], ms.Tensor([1.11], ms.float64))
    assert result.asnumpy() == pytest.approx((1.11 - 2.12) - 1.11)


def test_empty_lists():
    """
    Feature: Add operation with add_jit function on an empty list with an initial value
    Description: Apply the add_jit operation to an empty list with an initial value of 1
    Expectation: success and the result equals the initial value
    """
    empty_tuple = []
    result = op_init_jit(add_jit, empty_tuple, 1)
    assert result == 1


def test_single_element_lists1():
    """
    Feature: Add operation with add_jit function on a single-element integer list
    Description: Apply the add_jit operation to a single-element integer list
    Expectation: success and the result equals the single element's value
    """
    single_tuple = [
        41,
    ]
    result = op_noinit_jit(add_jit, single_tuple)
    assert result == 41


def test_single_element_lists2():
    """
    Feature: Add operation with add_jit function on a single-element tensor
    Description: Apply the add_jit operation to a single-element tensor
    Expectation: success and the result equals the tensor's value as a numpy array
    """
    tensor_single = ms.Tensor([41], ms.float64)
    result = op_noinit_jit(add_jit, [
        tensor_single,
    ])
    assert result.asnumpy() == 41


def test_single_element_lists3():
    """
    Feature: Add operation with add_jit function on a single-element integer list and single-element tensor
             with initial values
    Description: Apply the add_jit operation to a single-element integer list and single-element tensor,
                 both starting with an initial value [1]
    Expectation: success and the result for both cases equals the initial value plus 41
    """
    single_tuple = [
        41,
    ]
    tensor_single = ms.Tensor([41], ms.float64)
    assert op_init_jit(add_jit, single_tuple, 1) == 42
    assert op_init_jit(add_jit, [
        tensor_single,
    ], ms.Tensor([1], ms.float64)).asnumpy() == 42


def test_single_element_lists4():
    """
    Feature: Add operation with add_jit function on a single-element floating-point tensor
    Description: Apply the add_jit operation to a single-element floating-point tensor
    Expectation: success and the result equals the tensor's floating-point value as a numpy array
    """
    tensor_single = ms.Tensor([41.1], ms.float64)
    result = op_noinit_jit(add_jit, [
        tensor_single,
    ]).asnumpy()
    assert result == 41.1


def test_single_element_lists5():
    """
    Feature: Add operation with add_jit function on a single-element floating-point tensor
             with a floating-point initial tensor value
    Description: Apply the add_jit operation to a single-element floating-point tensor wrapped in a list starting
                 with an initial tensor value [1.1]
    Expectation: success and the result approximately equals the sum of the tensor's value and the initial value
    """
    tensor_single = ms.Tensor([41.1], ms.float64)
    result = op_init_jit(add_jit, [
        tensor_single,
    ], ms.Tensor([1.1], ms.float64)).asnumpy()
    assert result == pytest.approx(42.2)


def test_add_dicts_1():
    """
    Feature: Add operation with add_jit function on a dictionary's values
    Description: Apply the add_jit operation to the values of a dictionary
    Expectation: success and the result equals the sum of the dictionary’s values
    """
    a = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6}
    result = op_noinit_jit(add_jit, a)
    assert result == (1 + 2 + 3 + 4 + 5)


@ms.jit
def test_add_dicts_2():
    """
    Feature: Add operation with add_jit function on a dictionary's keys
    Description: Apply the add_jit operation to the keys of a dictionary
    Expectation: success and the result equals the sum of the dictionary’s keys
    """
    a = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6}
    result = op_noinit_jit(add_jit, a.keys())
    assert result == (1 + 2 + 3 + 4 + 5)


@ms.jit
def test_add_dicts_3():
    """
    Feature: Add operation with add_jit function on a dictionary's values
    Description: Apply the add_jit operation to the values of a dictionary
    Expectation: success and the result equals the sum of the dictionary’s values
    """
    a = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6}
    result = op_noinit_jit(add_jit, a.values())
    assert result == (2 + 3 + 4 + 5 + 6)


@ms.jit
def test_add_dicts_4():
    """
    Feature: Add operation with add_jit function on a dictionary's entries with an initial value
    Description: Apply the add_jit operation to a dictionary, including its initial integer value
    Expectation: success and the result equals the sum of the dictionary’s entries plus the initial value
    """
    a = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6}
    result = op_init_jit(add_jit, a, 1)
    assert result == (1 + 2 + 3 + 4 + 5 + 1)


@ms.jit
def test_add_dicts_5():
    """
    Feature: Add operation with add_jit function on a dictionary's keys with an initial value
    Description: Apply the add_jit operation to the keys of a dictionary, including its initial integer value
    Expectation: success and the result equals the sum of the dictionary’s keys plus the initial value
    """
    a = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6}
    result = op_init_jit(add_jit, a.keys(), 1)
    assert result == (1 + 2 + 3 + 4 + 5 + 1)


@ms.jit
def test_add_dicts_6():
    """
    Feature: Add operation with add_jit function on a dictionary's values with an initial value
    Description: Apply the add_jit operation to the values of a dictionary, including its initial integer value
    Expectation: success and the result equals the sum of the dictionary’s values plus the initial value
    """
    a = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6}
    result = op_init_jit(add_jit, a.values(), 1)
    assert result == (2 + 3 + 4 + 5 + 6 + 1)


@ms.jit
def test_add_dicts_7():
    """
    Feature: Add operation with add_jit function on a floating-point dictionary
    Description: Apply the add_jit operation to a floating-point dictionary
    Expectation: success and the result approximately equals the sum of the dictionary’s keys
    """
    a = {1.11: 2.12, 2.12: 3.13}
    result = op_noinit_jit(add_jit, a)
    assert result == pytest.approx(1.11 + 2.12)


@ms.jit
def test_add_dicts_8():
    """
    Feature: Add operation with add_jit function on the keys of a floating-point dictionary
    Description: Apply the add_jit operation to the keys of a floating-point dictionary
    Expectation: success and the result approximately equals the sum of the dictionary’s keys
    """
    a = {1.11: 2.12, 2.12: 3.13}
    result = op_noinit_jit(add_jit, a.keys())
    assert result == pytest.approx(1.11 + 2.12)


@ms.jit
def test_add_dicts_9():
    """
    Feature: Add operation with add_jit function on the values of a floating-point dictionary
    Description: Apply the add_jit operation to the values of a floating-point dictionary
    Expectation: success and the result approximately equals the sum of the dictionary’s values
    """
    a = {1.11: 2.12, 2.12: 3.13}
    result = op_noinit_jit(add_jit, a.values())
    assert result == pytest.approx(2.12 + 3.13)


@ms.jit
def test_add_dicts_10():
    """
    Feature: Add operation with add_jit function on a floating-point dictionary with an initial value
    Description: Apply the add_jit operation to a floating-point dictionary, starting with an initial value
    Expectation: success and the result approximately equals the sum of the dictionary’s entries plus the initial value
    """
    a = {1.11: 2.12, 2.12: 3.13}
    result = op_init_jit(add_jit, a, 1.11)
    assert result == pytest.approx(1.11 + 2.12 + 1.11)


@ms.jit
def test_add_dicts_11():
    """
    Feature: Add operation with add_jit function on the keys of a floating-point dictionary with an initial value
    Description: Apply the add_jit operation to the keys of a floating-point dictionary,
                 including its initial floating-point value
    Expectation: success and the result approximately equals the sum of the dictionary’s keys plus the initial value
    """
    a = {1.11: 2.12, 2.12: 3.13}
    result = op_init_jit(add_jit, a.keys(), 1.11)
    assert result == pytest.approx(1.11 + 2.12 + 1.11)


@ms.jit
def test_add_dicts_12():
    """
    Feature: Add operation with add_jit function on the values of a floating-point dictionary with an initial value
    Description: Apply the add_jit operation to the values of a floating-point dictionary,
                 including its initial floating-point value
    Expectation: success and the result approximately equals the sum of the dictionary’s values plus the initial value
    """
    a = {1.11: 2.12, 2.12: 3.13}
    result = op_init_jit(add_jit, a.values(), 1.11)
    assert result == pytest.approx(2.12 + 3.13 + 1.11)


@ms.jit
def test_add_dicts_13():
    """
    Feature: Add operation with add_jit function on a dictionary with tensor keys
    Description: Apply the add_jit operation to a dictionary using tensors as keys
    Expectation: success and the result as a numpy array approximately equals the sum of the tensor keys
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = {tensor1: tensor2, tensor3: tensor4}
    result = op_noinit_jit(add_jit, a)
    assert result.asnumpy() == pytest.approx(1.11 + 3.13)


@ms.jit
def test_add_dicts_14():
    """
    Feature: Add operation with add_jit function on a dictionary with tensor keys without an initial value
    Description: Apply the add_jit operation to the keys of a dictionary with tensors, without an initial value
    Expectation: success and the result as a numpy array approximately equals the sum of the tensor keys
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = {tensor1: tensor2, tensor3: tensor4}
    result = op_noinit_jit(add_jit, a.keys())
    assert result.asnumpy() == pytest.approx(1.11 + 3.13)


@ms.jit
def test_add_dicts_15():
    """
    Feature: Add operation with add_jit function on a dictionary with tensor values without an initial value
    Description: Apply the add_jit operation to the values of a dictionary with tensors, without an initial value
    Expectation: success and the result as a numpy array approximately equals the sum of the tensor values
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = {tensor1: tensor2, tensor3: tensor4}
    result = op_noinit_jit(add_jit, a.values())
    assert result.asnumpy() == pytest.approx(2.12 + 4.14)


@ms.jit
def test_add_dicts_16():
    """
    Feature: Add operation with add_jit function on a dictionary with tensor keys and an initial value
    Description: Apply the add_jit operation to a dictionary with tensor keys, starting with an initial tensor value
    Expectation: The result should be successful, and as a numpy array, it is expected to approximately
                 equal the sum of tensor keys added to the initial value.
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = {tensor1: tensor2, tensor3: tensor4}
    result = op_init_jit(add_jit, a, 1.11)
    assert result.asnumpy() == pytest.approx(1.11 + 3.13 + 1.11)


@ms.jit
def test_add_dicts_17():
    """
    Feature: Add operation with add_jit function on the keys of a dictionary with tensors and an initial value
    Description: Apply the add_jit operation to the keys of a dictionary with tensors, including an initial tensor value
    Expectation: success and the result as a numpy array approximately equals
                 the sum of the tensor keys plus the initial value
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = {tensor1: tensor2, tensor3: tensor4}
    result = op_init_jit(add_jit, a.keys(), 1.11)
    assert result.asnumpy() == pytest.approx(1.11 + 3.13 + 1.11)


@ms.jit
def test_add_dicts_18():
    """
    Feature: Add operation with add_jit function on the values of a dictionary with tensors and an initial value
    Description: Apply the add_jit operation to the values of a dictionary with tensors,
                 including an initial tensor value
    Expectation: success and the result as a numpy array approximately equals
                 the sum of the tensor values plus the initial value
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = {tensor1: tensor2, tensor3: tensor4}
    result = op_init_jit(add_jit, a.values(), 1.11)
    assert result.asnumpy() == pytest.approx(2.12 + 4.14 + 1.11)


@ms.jit
def test_multiply_dicts_1():
    """
    Feature: Multiply operation with multiply_jit function on a dictionary's values
    Description: Apply the multiply_jit operation to multiply the values of a dictionary
    Expectation: success and the result equals the product of the dictionary’s values
    """
    a = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6}
    result = op_noinit_jit(multiply_jit, a)
    assert result == 120


@ms.jit
def test_multiply_dicts_2():
    """
    Feature: Multiply operation with multiply_jit function on a dictionary's keys
    Description: Apply the multiply_jit operation to multiply the keys of a dictionary
    Expectation: success and the result equals the product of the dictionary’s keys
    """
    a = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6}
    result = op_noinit_jit(multiply_jit, a.keys())
    assert result == 120


@ms.jit
def test_multiply_dicts_3():
    """
    Feature: Multiply operation with multiply_jit function on a dictionary's values without an initial value
    Description: Apply the multiply_jit operation to multiply the values of a dictionary, without an initial value
    Expectation: success and the result equals the product of the dictionary’s values
    """
    a = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6}
    result = op_noinit_jit(multiply_jit, a.values())
    assert result == 720


@ms.jit
def test_multiply_dicts_4():
    """
    Feature: Multiply operation with multiply_jit function on a dictionary's entries with an initial value
    Description: Apply the multiply_jit operation to a dictionary including its initial integer value
    Expectation: success and the result equals the product of the dictionary’s entries multiplied by the initial value
    """
    a = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6}
    result = op_init_jit(multiply_jit, a, 2)
    assert result == 240


@ms.jit
def test_multiply_dicts_5():
    """
    Feature: Multiply operation with multiply_jit function on a dictionary's keys with an initial value
    Description: Apply the multiply_jit operation to the keys of a dictionary including its initial integer value
    Expectation: success and the result equals the product of the dictionary’s keys multiplied by the initial value
    """
    a = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6}
    result = op_init_jit(multiply_jit, a.keys(), 2)
    assert result == 240


@ms.jit
def test_multiply_dicts_6():
    """
    Feature: Multiply operation with multiply_jit function on a dictionary's values with an initial value
    Description: Apply the multiply_jit operation to the values of a dictionary including its initial integer value
    Expectation: success and the result equals the product of the dictionary's values multiplied by the initial value
    """
    a = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6}
    result = op_init_jit(multiply_jit, a.values(), 2)
    assert result == 1440


@ms.jit
def test_multiply_dicts_7():
    """
    Feature: Multiply operation with multiply_jit function on a floating-point dictionary
    Description: Apply the multiply_jit operation to a floating-point dictionary
    Expectation: success and the result approximately equals the product of the dictionary's keys
    """
    a = {1.11: 2.12, 2.12: 3.13}
    result = op_noinit_jit(multiply_jit, a)
    assert result == pytest.approx(1.11 * 2.12)


@ms.jit
def test_multiply_dicts_8():
    """
    Feature: Multiply operation with multiply_jit function on the keys of a floating-point dictionary
    Description: Apply the multiply_jit operation to the keys of a floating-point dictionary
    Expectation: success and the result approximately equals the product of the dictionary's keys
    """
    a = {1.11: 2.12, 2.12: 3.13}
    result = op_noinit_jit(multiply_jit, a.keys())
    assert result == pytest.approx(1.11 * 2.12)


@ms.jit
def test_multiply_dicts_9():
    """
    Feature: Multiply operation with multiply_jit function on the values of a floating-point dictionary
    Description: Apply the multiply_jit operation to the values of a floating-point dictionary
    Expectation: success and the result approximately equals the product of the dictionary's values
    """
    a = {1.11: 2.12, 2.12: 3.13}
    result = op_noinit_jit(multiply_jit, a.values())
    assert result == pytest.approx(2.12 * 3.13)


@ms.jit
def test_multiply_dicts_10():
    """
    Feature: Multiply operation with multiply_jit function on a floating-point dictionary with an initial value
    Description: Apply the multiply_jit operation to a floating-point dictionary, starting with an initial value
    Expectation: success and the result approximately equals the product of the dictionary's entries
                 multiplied by the initial value
    """
    a = {1.11: 2.12, 2.12: 3.13}
    result = op_init_jit(multiply_jit, a, 1.11)
    assert result == pytest.approx(1.11 * 2.12 * 1.11)


@ms.jit
def test_multiply_dicts_11():
    """
    Feature: Multiply operation with multiply_jit function on the keys of a floating-point dictionary
             with an initial value
    Description: Apply the multiply_jit operation to the keys of a floating-point dictionary, including an initial value
    Expectation: success and the result approximately equals the product of the dictionary's keys multiplied
                 by the initial value
    """
    a = {1.11: 2.12, 2.12: 3.13}
    result = op_init_jit(multiply_jit, a.keys(), 1.11)
    assert result == pytest.approx(1.11 * 2.12 * 1.11)


@ms.jit
def test_multiply_dicts_12():
    """
    Feature: Multiply operation with multiply_jit function on the values of a floating-point dictionary
             with an initial value
    Description: Apply the multiply_jit operation to the values of a floating-point dictionary,
                 including an initial value
    Expectation: success and the result approximately equals the product of the dictionary's values multiplied
                 by the initial value
    """
    a = {1.11: 2.12, 2.12: 3.13}
    result = op_init_jit(multiply_jit, a.values(), 1.11)
    assert result == pytest.approx(2.12 * 3.13 * 1.11)


@ms.jit
def test_multiply_dicts_13():
    """
    Feature: Multiply operation with multiply_jit function on a dictionary including tensors
    Description: Apply the multiply_jit operation to a dictionary including tensors
    Expectation: success and the result as a numpy array approximately equals the product of the tensor keys
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = {tensor1: tensor2, tensor3: tensor4}
    result = op_noinit_jit(multiply_jit, a)
    assert result.asnumpy() == pytest.approx(1.11 * 3.13)


@ms.jit
def test_multiply_dicts_14():
    """
    Feature: Multiply operation with multiply_jit function on the tensor keys of a dictionary
    Description: Apply the multiply_jit operation to the tensor keys of a dictionary
    Expectation: success and the result as a numpy array approximately equals the product of the tensor keys
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = {tensor1: tensor2, tensor3: tensor4}
    result = op_noinit_jit(multiply_jit, a.keys())
    assert result.asnumpy() == pytest.approx(1.11 * 3.13)


@ms.jit
def test_multiply_dicts_15():
    """
    Feature: Multiply operation with multiply_jit function on the tensor values of a dictionary
    Description: Apply the multiply_jit operation to the tensor values of a dictionary
    Expectation: success and the result as a numpy array approximately equals the product of the tensor values
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = {tensor1: tensor2, tensor3: tensor4}
    result = op_noinit_jit(multiply_jit, a.values())
    assert result.asnumpy() == pytest.approx(2.12 * 4.14)


@ms.jit
def test_multiply_dicts_16():
    """
    Feature: Multiply operation with multiply_jit function on a dictionary including tensors with an initial value
    Description: Apply the multiply_jit operation to a dictionary including tensors,
                 starting with an initial tensor value
    Expectation: success and the result as a numpy array approximately
                 equals the product of the tensor keys plus the initial tensor value
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = {tensor1: tensor2, tensor3: tensor4}
    result = op_init_jit(multiply_jit, a, 1.11)
    assert result.asnumpy() == pytest.approx(1.11 * 3.13 * 1.11)


@ms.jit
def test_multiply_dicts_17():
    """
    Feature: Multiply operation with multiply_jit function on the keys of a dictionary including tensors
             with an initial value
    Description: Apply the multiply_jit operation to the keys of a dictionary including tensors,
                 starting with an initial tensor value
    Expectation: success and the result as a numpy array approximately equals the product of the tensor keys
                 multiplied by the initial tensor value
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = {tensor1: tensor2, tensor3: tensor4}
    result = op_init_jit(multiply_jit, a.keys(), 1.11)
    assert result.asnumpy() == pytest.approx(1.11 * 3.13 * 1.11)


@ms.jit
def test_multiply_dicts_18():
    """
    Feature: Multiply operation with multiply_jit function on the values of a dictionary including tensors
             with an initial value
    Description: Apply the multiply_jit operation to the values of a dictionary including tensors,
                 starting with an initial tensor value
    Expectation: success and the result as a numpy array approximately
                 equals the product of the tensor values multiplied by the initial tensor value
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = {tensor1: tensor2, tensor3: tensor4}
    result = op_init_jit(multiply_jit, a.values(), 1.11)
    assert result.asnumpy() == pytest.approx(2.12 * 4.14 * 1.11)


@ms.jit
def test_sub_dicts_1():
    """
    Feature: Subtract operation with sub_jit function on a dictionary
    Description: Apply the sub_jit operation to a dictionary
    Expectation: success and the result equals the subtraction of the dictionary’s keys from each other
    """
    a = {1: 2, 2: 3}
    result = op_noinit_jit(sub_jit, a)
    assert result == (1 - 2)


@ms.jit
def test_sub_dicts_2():
    """
    Feature: Subtract operation with sub_jit function on the keys of a dictionary
    Description: Apply the sub_jit operation to the keys of a dictionary
    Expectation: success and the result equals the subtraction of the keys from each other
    """
    a = {1: 2, 2: 3}
    result = op_noinit_jit(sub_jit, a.keys())
    assert result == (1 - 2)


@ms.jit
def test_sub_dicts_3():
    """
    Feature: Subtract operation with sub_jit function on the values of a dictionary
    Description: Apply the sub_jit operation to the values of a dictionary
    Expectation: success and the result equals the subtraction of the values from each other
    """
    a = {1: 2, 2: 3}
    result = op_noinit_jit(sub_jit, a.values())
    assert result == (2 - 3)


@ms.jit
def test_sub_dicts_4():
    """
    Feature: Subtract operation with sub_jit function on a dictionary with an initial value
    Description: Apply the sub_jit operation to a dictionary, including an initial value
    Expectation: success and the result equals the initial value subtracted by the dictionary’s keys and values
    """
    a = {1: 2, 2: 3}
    result = op_init_jit(sub_jit, a, 1)
    assert result == (1 - 1 - 2)


@ms.jit
def test_sub_dicts_5():
    """
    Feature: Subtract operation with sub_jit function on the keys of a dictionary with an initial value
    Description: Apply the sub_jit operation to the keys of a dictionary, starting with an initial value
    Expectation: success and the result equals the initial value subtracted by the dictionary’s keys
    """
    a = {1: 2, 2: 3}
    result = op_init_jit(sub_jit, a.keys(), 1)
    assert result == (1 - 1 - 2)


@ms.jit
def test_sub_dicts_6():
    """
    Feature: Subtract operation with sub_jit function on the values of a dictionary with an initial value
    Description: Apply the sub_jit operation to the values of a dictionary, starting with an initial value
    Expectation: success and the result equals the initial value subtracted by the dictionary’s values
    """
    a = {1: 2, 2: 3}
    result = op_init_jit(sub_jit, a.values(), 1)
    assert result == (1 - 2 - 3)


@ms.jit
def test_sub_dicts_7():
    """
    Feature: Subtract operation with sub_jit function on a floating-point dictionary
    Description: Apply the sub_jit operation to a floating-point dictionary
    Expectation: success and the result approximately equals the subtraction of the dictionary’s keys from each other
    """
    a = {1.11: 2.12, 2.12: 3.13}
    result = op_noinit_jit(sub_jit, a)
    assert result == pytest.approx(1.11 - 2.12)


@ms.jit
def test_sub_dicts_8():
    """
    Feature: Subtract operation with sub_jit function on the keys of a floating-point dictionary
    Description: Apply the sub_jit operation to the keys of a floating-point dictionary
    Expectation: success and the result approximately equals the subtraction of the keys from each other
    """
    a = {1.11: 2.12, 2.12: 3.13}
    result = op_noinit_jit(sub_jit, a.keys())
    assert result == pytest.approx(1.11 - 2.12)


@ms.jit
def test_sub_dicts_9():
    """
    Feature: Subtract operation with sub_jit function on the values of a floating-point dictionary
    Description: Apply the sub_jit operation to the values of a floating-point dictionary
    Expectation: success and the result approximately equals the subtraction of the values from each other
    """
    a = {1.11: 2.12, 2.12: 3.13}
    result = op_noinit_jit(sub_jit, a.values())
    assert result == pytest.approx(2.12 - 3.13)


@ms.jit
def test_sub_dicts_10():
    """
    Feature: Subtract operation with sub_jit function on a floating-point dictionary with an initial value
    Description: Apply the sub_jit operation to a floating-point dictionary with an initial value
    Expectation: success and the result approximately equals the initial value subtracted by the dictionary's values
    """
    a = {1.11: 2.12, 2.12: 3.13}
    result = op_init_jit(sub_jit, a, 1.11)
    assert result == pytest.approx(1.11 - 1.11 - 2.12)


@ms.jit
def test_sub_dicts_11():
    """
    Feature: Subtract operation with sub_jit function on the keys of a floating-point dictionary with an initial value
    Description: Apply the sub_jit operation to the keys of a floating-point dictionary with an initial value
    Expectation: success and the result approximately equals the initial value subtracted by the dictionary's keys
    """
    a = {1.11: 2.12, 2.12: 3.13}
    result = op_init_jit(sub_jit, a.keys(), 1.11)
    assert result == pytest.approx(1.11 - 2.12 - 1.11)


@ms.jit
def test_sub_dicts_12():
    """
    Feature: Subtract operation with sub_jit function on the values of a floating-point dictionary with an initial value
    Description: Apply the sub_jit operation to the values of a floating-point dictionary with an initial value
    Expectation: success and the result approximately equals the initial value subtracted by the dictionary's values
    """
    a = {1.11: 2.12, 2.12: 3.13}
    result = op_init_jit(sub_jit, a.values(), 1.11)
    assert result == pytest.approx(1.11 - 2.12 - 3.13)


@ms.jit
def test_sub_dicts_13():
    """
    Feature: Subtract operation with sub_jit function on a dictionary including tensors
    Description: Apply the sub_jit operation to a dictionary including tensors
    Expectation: success and the result as a numpy array approximately equals
                 the subtraction of the tensor keys from each other
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = {tensor1: tensor2, tensor3: tensor4}
    result = op_noinit_jit(sub_jit, a)
    assert result.asnumpy() == pytest.approx(1.11 - 3.13)


@ms.jit
def test_sub_dicts_14():
    """
    Feature: Subtract operation with sub_jit function on the keys of a dictionary including tensors
    Description: Apply the sub_jit operation to the keys of a dictionary including tensors
    Expectation: success and the result as a numpy array approximately equals
                 the subtraction of the tensor keys from each other
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = {tensor1: tensor2, tensor3: tensor4}
    result = op_noinit_jit(sub_jit, a.keys())
    assert result.asnumpy() == pytest.approx(1.11 - 3.13)


@ms.jit
def test_sub_dicts_15():
    """
    Feature: Subtract operation with sub_jit function on the values of a dictionary including tensors
    Description: Apply the sub_jit operation to the values of a dictionary including tensors
    Expectation: success and the result as a numpy array approximately equals
                 the subtraction of the tensor values from each other
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = {tensor1: tensor2, tensor3: tensor4}
    result = op_noinit_jit(sub_jit, a.values())
    assert result.asnumpy() == pytest.approx(2.12 - 4.14)


def test_sub_dicts_16():
    """
    Feature: Subtract operation with sub_jit function on a dictionary including tensors with an initial tensor value
    Description: Apply the sub_jit operation to a dictionary including tensors, starting with an initial tensor value
    Expectation: success and the result as a numpy array approximately equals
                 the initial tensor value subtracted by the tensor keys
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = {tensor1: tensor2, tensor3: tensor4}
    result = op_init_jit(sub_jit, a, ms.Tensor([1.11], ms.float64))
    assert result.asnumpy() == pytest.approx(1.11 - 1.11 - 3.13)


@ms.jit
def test_sub_dicts_17():
    """
    Feature: Subtract operation with sub_jit function on the keys of a dictionary
             including tensors with an initial tensor value
    Description: Apply the sub_jit operation to the keys of a dictionary including tensors,
                 starting with an initial tensor value
    Expectation: success and the result as a numpy array approximately equals
                 the initial tensor value subtracted by the tensor keys
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = {tensor1: tensor2, tensor3: tensor4}
    result = op_init_jit(sub_jit, a.keys(), ms.Tensor([1.11], ms.float64))
    assert result.asnumpy() == pytest.approx(1.11 - 1.11 - 3.13)


@ms.jit
def test_sub_dicts_18():
    """
    Feature: Subtract operation with sub_jit function on the values of a dictionary including tensors
             with an initial tensor value
    Description: Apply the sub_jit operation to the values of a dictionary including tensors,
                 starting with an initial tensor value
    Expectation: success and the result as a numpy array approximately equals
                 the initial tensor value subtracted by the tensor values
    """
    tensor1 = ms.Tensor([1.11], ms.float64)
    tensor2 = ms.Tensor([2.12], ms.float64)
    tensor3 = ms.Tensor([3.13], ms.float64)
    tensor4 = ms.Tensor([4.14], ms.float64)
    a = {tensor1: tensor2, tensor3: tensor4}
    result = op_init_jit(sub_jit, a.values(), ms.Tensor([1.11], ms.float64))
    assert result.asnumpy() == pytest.approx(1.11 - 2.12 - 4.14)
