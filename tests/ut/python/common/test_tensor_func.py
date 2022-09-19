from tensor_fun import *
import tensor_fun
import numpy as np
import pytest
import logging
from array import array
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_bernoulli_fun():
    """
    Feature: bernoulli_fun
    Description: test the function of bernoulli_fun.
    Expectation: success
    """
    logger.info("test_bernoulli_fun")
    input_x = Tensor(np.array([1, 2, 3]), mindspore.int64)
    output = tensor_fun.bernoulli_fun(input_x, seed = 1)
    assert output.shape == (3,)
    assert output.dtype == mindspore.int64
    assert isinstance(output, Tensor)
    
def test_multinomial():
    """
    Feature: multinomial
    Description: test the function of multinomial.
    Expectation: success
    """
    logger.info("test_multinomial")
    input_x = Tensor(np.array([1, 2, 1, 4, 5, 6, 7, 8]), mindspore.int64)
    output = multinomial(input_x, 4, seed = 0)
    assert output.shape == (4,)
    assert output.dtype == mindspore.int64
    assert isinstance(output, Tensor)
    
def test_poisson():
    """
    Feature: poisson
    Description: test the function of poisson.
    Expectation: success
    """
    logger.info("test_poission")
    input_x = Tensor(np.array([[1, 2, 3], [4, 5, 6]]), mindspore.int64)
    output = poisson(input_x, seed = 0)
    assert output.shape == (2, 3)
    assert output.dtype == mindspore.int64
    assert isinstance(output, Tensor)
    
def test_rand_like():
    """
    Feature: rand_like
    Description: test the function of rand_like.
    Expectation: success
    """
    logger.info("test_rand_like")
    input_x = Tensor(np.array([[1, 2, 3, 9],[1, 2, 3, 9]]), mindspore.int8)
    output = rand_like(input_x, seed = 0)
    assert output.shape == (2, 4)
    assert output.dtype == mindspore.float64
    assert isinstance(output, Tensor)
    
def test_randint_like():
    """
    Feature: randint_like
    Description: test the function of randint_like.
    Expectation: success
    """
    logger.info("test_randint_like")
    input_x = Tensor(np.array([1., 2., 3., 4., 5.]), mindspore.float32)
    output = randint_like(input_x, 20, 100, seed = 0)
    assert output.shape == (5, )
    assert output.dtype == mindspore.int64
    assert isinstance(output, Tensor)
    assert output[output.argmax()] <= 100
    assert output[output.argmin()] >= 20
    
def test_randn_like():
    """
    Feature: randn_like
    Description: test the function of randn_like.
    Expectation: success
    """
    logger.info("test_randn_like")
    input_p = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), mindspore.int32)
    output = randn_like(input_p, seed = 0)
    assert output.shape == (2, 5)
    assert output.dtype == mindspore.float32
    assert isinstance(output, Tensor)
    
def test_sparse_coo_tensor():
    """
    Feature: sparse_coo_tensor
    Description: test the function of sparse_coo_tensor.
    Expectation: success
    """
    logger.info("test_sparse_coo_tensor")
    indices = Tensor([[0, 1], [1, 2]], dtype=mindspore.int32)
    values = Tensor([1, 2], dtype=mindspore.float32)
    shape = (3, 4)
    output = sparse_coo_tensor(indices, values, shape)
    cmp = Tensor([1,2])
    assert output.shape == (3, 4)
    assert output.dtype == mindspore.float32
    assert (output.values==cmp).sum()==Tensor(2)
    
def test_as_tensor():
    """
    Feature: as_tensor
    Description: test the function of as_tensor.
    Expectation: success
    """
    logger.info("test_as_tensor")
    input_data = numpy.array([1, 2, 3])
    ms_tensor = as_tensor(input_data)
    assert ms_tensor.shape == (3, )
    assert ms_tensor.dtype == mindspore.int64
    assert isinstance(ms_tensor, Tensor)
    
def test_as_strided():
    """
    Feature: as_strided
    Description: test the function of as_strided.
    Expectation: success
    """
    logger.info("test_as_strided")
    X = numpy.arange(9, dtype=np.int32).reshape(3,3)
    output = as_strided(X, (2, 2), (1, 1))
    assert output.shape == (2, 2)
    assert output.dtype == mindspore.int32
    assert isinstance(output, Tensor)
    
def test_frombuffer():
    """
    Feature: frombuffer
    Description: test the function of frombuffer.
    Expectation: success
    """
    logger.info("test_frombuffer")
    input_array = array("d", [1, 2, 3, 4]) 
    output = frombuffer(input_array, mindspore.int32)
    assert output.shape == (4, )
    assert output.dtype == mindspore.int32
    assert sum(output == Tensor([1, 2, 3, 4]))==Tensor(4)
    assert isinstance(output, Tensor)

def test_empty_strided():
    """
    Feature: empty_strided
    Description: test the function of empty_strided.
    Expectation: success
    """
    size = (3, 3)
    stride = (1, 3)
    output = empty_strided(size, stride)
    assert output.shape == (3, 3)
    assert output.dtype == mindspore.float64
    
def test_randpermn():
    """
    Feature: randpermn
    Description: test the function of randpermn.
    Expectation: success
    """
    n = 6
    output = randpermn(n)
    for i in [0, 1, 2, 3, 4, 5]:
        assert i in output
    assert output.shape == (6, )
    assert isinstance(output, Tensor)

    
if __name__ == "__main__":
    test_as_strided()
    test_as_tensor()
    test_bernoulli_fun()
    test_empty_strided()
    test_frombuffer()
    test_multinomial()
    test_poisson()
    test_rand_like()
    test_randint_like()
    test_randn_like()
    test_randpermn()
    test_sparse_coo_tensor()
    logger.info("ut test end! all test passed!")