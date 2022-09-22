# Copyright 2022 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
import time
import pytest
import numpy as np


import mindspore as mn
import mindspore.nn as nn
import mindspore.context as context

from mindspore import Tensor
from mindspore.ops import functional as F
from mindspore.ops.operations import _inner_ops as inner
from mindspore.ops.composite import GradOperation

context.set_context(mode=context.GRAPH_MODE, device_target="GPU")


class Bernoulli(nn.Cell):
    def __init__(self):
        super(Bernoulli, self).__init__()
        self.bernoulli = F.bernoulli

    def construct(self, x, p):
        return self.bernoulli(x, p)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli():
    """
    Feature: bernoulli function
    Description: test cases for Bernoulli
    Expectation: the result matches scipy
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
    x_shape = [32, 16, 2, 5]
    x = np.ones(x_shape).astype(np.float32)
    bernoulli = Bernoulli()
    tx = Tensor(x)
    output = bernoulli(tx, 0.5)
    # check output
    output_np = output.asnumpy()
    nonzero_count = np.count_nonzero(output_np)
    elem_count = x.size
    assert elem_count * 0.4 < nonzero_count < elem_count * 0.6


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_attr_value_support():
    """
    Feature: bernoulli function
    Description: test values that seed support: a non-negative integer
    Expectation: run success
    """
    array_x = np.random.random(size=(15, 26, 2, 8, 10))
    x = Tensor(array_x)
    bernoulli = F.bernoulli
    bernoulli(x=x, seed=0)
    bernoulli(x=x, seed=1)
    bernoulli(x=x, seed=10)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_attr_value_err():
    """
    Feature: bernoulli function
    Description: test case for seed as a negative integer
    Expectation: exception with ValueError
    """
    try:
        array_x = np.random.random(size=(15, 26, 2, 8, 10))
        x = Tensor(array_x)
        bernoulli = F.bernoulli
        bernoulli(x=x, seed=-10)

    except ValueError as err:
        assert ' must be -1 or a non-negative integer' in str(err)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_attr_type_support():
    """
    Feature: bernoulli function
    Description: test case for seed as a positive integer
    Expectation: run success
    """
    array_x = np.random.random(size=(15, 26, 2, 8, 10))
    x = Tensor(array_x)
    bernoulli = F.bernoulli
    bernoulli(x=x, seed=10100)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_attr_type_err():
    """
    Feature: bernoulli function
    Description: test case for seed as a float
    Expectation: exception with TypeError
    """
    try:
        array_x = np.random.random(size=(15, 26, 2, 8, 10))
        x = Tensor(array_x)
        bernoulli = F.bernoulli
        bernoulli(x=x, seed=1.5)

    except TypeError as err:
        assert "should be 'int'" in str(err)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_input_x_type_support():
    """
    Feature: bernoulli function
    Description: test the type that input_x support: Tensor
    Expectation: run success
    """
    array_x = np.random.random(size=(15, 26, 2, 8, 10))
    x = Tensor(array_x)
    bernoulli = F.bernoulli
    bernoulli(x=x)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_input_x_type_err():
    """
    Feature: bernoulli function
    Description: test case for input_x as an array
    Expectation: exception with TypeError
    """
    try:
        array_x = np.random.random(size=(15, 26, 2, 8, 10))
        bernoulli = F.bernoulli
        bernoulli(x=array_x)

    except TypeError as err:
        assert 'must be a Tensor' in str(err)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_input_x_p_shape():
    """
    Feature: bernoulli function
    Description: test all the shape that input_x and input_p support (0D-7D)
    Expectation: run success
    """
    bernoulli = F.bernoulli
    x_0d = Tensor(np.random.random(size=()))
    x_1d = Tensor(np.random.random(size=10))
    x_2d = Tensor(np.random.random(size=(10, 9)))
    x_3d = Tensor(np.random.random(size=(10, 9, 8)))
    x_4d = Tensor(np.random.random(size=(10, 9, 8, 7)))
    x_5d = Tensor(np.random.random(size=(10, 9, 8, 7, 6)))
    x_6d = Tensor(np.random.random(size=(10, 9, 8, 7, 6, 5)))
    x_7d = Tensor(np.random.random(size=(10, 9, 8, 7, 6, 5, 4)))

    bernoulli(x=x_0d, p=x_0d)
    bernoulli(x=x_1d, p=x_1d)
    bernoulli(x=x_2d, p=x_2d)
    bernoulli(x=x_3d, p=x_3d)
    bernoulli(x=x_4d, p=x_4d)
    bernoulli(x=x_5d, p=x_5d)
    bernoulli(x=x_6d, p=x_6d)
    bernoulli(x=x_7d, p=x_7d)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_input_x_data_type():
    """
    Feature: bernoulli function
    Description: test all the data types that input_x should support
    Expectation: run success
    """
    bernoulli = F.bernoulli
    x_1 = Tensor(np.random.random(size=(4, 8, 12, 16)), dtype=mn.int8)
    x_2 = Tensor(np.random.random(size=(4, 8, 12, 16)), dtype=mn.int16)
    x_3 = Tensor(np.random.random(size=(4, 8, 12, 16)), dtype=mn.int32)
    x_4 = Tensor(np.random.random(size=(4, 8, 12, 16)), dtype=mn.int64)
    x_5 = Tensor(np.random.random(size=(4, 8, 12, 16)), dtype=mn.uint8)
    x_6 = Tensor(np.random.random(size=(4, 8, 12, 16)), dtype=mn.float32)
    x_7 = Tensor(np.random.random(size=(4, 8, 12, 16)), dtype=mn.float64)
    x_8 = Tensor(np.random.random(size=(4, 8, 12, 16)), dtype=mn.bool_)

    bernoulli(x=x_1)
    bernoulli(x=x_2)
    bernoulli(x=x_3)
    bernoulli(x=x_4)
    bernoulli(x=x_5)
    bernoulli(x=x_6)
    bernoulli(x=x_7)
    bernoulli(x=x_8)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_input_x_data_type_err():
    """
    Feature: bernoulli function
    Description: test data types of input_x as Tensor[Float16]
    Expectation: Exception with TypeError
    """
    try:
        bernoulli = F.bernoulli
        x = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float16)
        bernoulli(x=x)

    except TypeError as err:
        assert 'must be a type of { Tensor[Bool], Tensor[Int16], Tensor[Int8], Tensor[Int32], Tensor[Int64],' \
               ' Tensor[UInt8], Tensor[Float32], Tensor[Float64],}' in str(err)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_input_p_type_support():
    """
    Feature: bernoulli function
    Description: test all the types that input_p should support: Tensor[Float] or Float
    Expectation: run success
    """
    bernoulli = F.bernoulli
    x = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float32)
    p_1 = x
    p_2 = 0.8
    bernoulli(x=x, p=p_1)
    bernoulli(x=x, p=p_2)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_input_p_type_err():
    """
    Feature: bernoulli function
    Description: test case for the data type of input_p as an int
    Expectation: exception with TypeError
    """
    try:
        bernoulli = F.bernoulli
        x = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float32)
        p = 1
        bernoulli(x=x, p=p)
    except TypeError as err:
        assert 'must be a type of { Float32, Float64,}' in str(err)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_input_p_data_type_support():
    """
    Feature: bernoulli function
    Description: Test all the data types that input_p should support: float, Tensor[float32],float[64]
    Expectation: run success
    """
    bernoulli = F.bernoulli
    p_1 = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float32)
    p_2 = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float64)
    p_3 = 0.7

    bernoulli(x=p_1, p=p_1)
    bernoulli(x=p_2, p=p_2)
    bernoulli(x=p_1, p=p_3)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_input_p_data_type_err():
    """
    Feature: bernoulli function
    Description: test case for the data type of input_p as Tensor[float16]
    Expectation: exception with TypeError
    """
    try:
        bernoulli = F.bernoulli
        x = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float32)
        p = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float16)
        bernoulli(x=x, p=p)

    except TypeError as err:
        assert "must be a type of { Tensor[Float32], Tensor[Float64],}" in str(err)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_input_p_broadcast():
    """
    Feature: bernoulli function
    Description: test case for the broadcast of input_p
    Expectation: run success
    """
    bernoulli = F.bernoulli
    x = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float32)
    p_0 = 0.8
    p_1 = Tensor(np.random.random(size=10), dtype=mn.float32)
    p_2 = Tensor(np.random.random(size=(8, 10)), dtype=mn.float32)
    p_3 = Tensor(np.random.random(size=(2, 8, 10)), dtype=mn.float32)
    p_4 = Tensor(np.random.random(size=(26, 2, 8, 10)), dtype=mn.float32)

    bernoulli(x=x, p=p_0)
    bernoulli(x=x, p=p_1)
    bernoulli(x=x, p=p_2)
    bernoulli(x=x, p=p_3)
    bernoulli(x=x, p=p_4)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_input_p_broadcast_err():
    """
    Feature: bernoulli function
    Description: test case when input_p can not broadcast to have the same shape of input_x
    Expectation: exception with an error
    """
    try:
        bernoulli = F.bernoulli
        x = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float32)
        p = Tensor(np.random.random(size=(2, 8)), dtype=mn.float32)
        bernoulli(x=x, p=p)
    except RuntimeError as err:
        assert ' cannot be broadcast to the shape of input x' in str(err)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_attr_default_value():
    """
    Feature: bernoulli function
    Description: test if the default value of seed is -1
    Expectation: run success
    """
    x = Tensor(np.random.random(size=(15, 26, 2, 8, 10)))
    p = Tensor(np.random.random(size=(15, 26, 2, 8, 10)))

    bernoulli_1 = Bernoulli()
    output1 = bernoulli_1(x=x, p=p)
    time.sleep(1)
    bernoulli_2 = Bernoulli()
    output2 = bernoulli_2(x=x, p=p)

    res = output1 == output2
    res_array = res.asnumpy()
    assert np.count_nonzero(res_array) != res_array.size


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_grad():
    """
    Feature: bernoulli function
    Description: test case for the bernoulli_grad function
    Expectation: the result is an all-zeros Tensor
    """
    array_x = np.random.random(size=(5, 4))
    array_p = np.random.random(size=(5, 4))
    x_mn = Tensor(array_x)
    p_mn = Tensor(array_p)
    shape = x_mn.shape

    output_grad_np = np.random.random(size=(5, 4))
    output_grad_mn = Tensor(output_grad_np)

    bernoulli_net_mn = Bernoulli()
    grad = GradOperation(sens_param=True, get_all=True)
    bernoulli_grad = grad(bernoulli_net_mn)
    res_mn = bernoulli_grad(x_mn, p_mn, output_grad_mn)

    expectation = np.zeros(shape=shape)
    res = res_mn[1].asnumpy() == expectation
    assert np.count_nonzero(res) == expectation.size


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
class BernoulliDynamic(nn.Cell):
    def __init__(self):
        super(BernoulliDynamic, self).__init__()
        self.test_dynamic = inner.GpuConvertToDynamicShape()
        self.bernoulli = F.bernoulli

    def construct(self, x, p):
        x = self.test_dynamic(x)
        p = self.test_dynamic(p)
        return self.bernoulli(x, p)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic():
    """
    Feature: bernoulli function
    Description: test cases for Bernoulli
    Expectation: the result matches scipy
    """
    x = np.ones([32, 16, 2, 5]).astype(np.float32)
    p = np.ones([5]).astype(np.float32) * 0.5
    net = BernoulliDynamic()

    output = net(Tensor(x), Tensor(p))
    nonzero_count = np.count_nonzero(output.asnumpy())
    elem_count = x.size
    assert elem_count * 0.4 < nonzero_count < elem_count * 0.6


@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic_grad():
    """
    Feature: bernoulli function
    Description: test case for the bernoulli_dynamic_grad function
    Expectation: the result is an all-zeros Tensor
    """
    x = Tensor(np.random.random(size=(5, 5)))
    p = Tensor(np.random.random(size=(5, 5)))
    shape = x.shape

    bernoulli_net = BernoulliDynamic()
    output_grad = Tensor(np.random.random(size=(5, 5)))
    grad = GradOperation(sens_param=True, get_all=True)
    bernoulli_grad = grad(bernoulli_net)
    out_grad = bernoulli_grad(x, p, output_grad)
    out_grad_p_np = out_grad[1].asnumpy()
    grad_p = np.zeros(shape=shape)
    res_grad_p = out_grad_p_np == grad_p

    assert isinstance(out_grad, tuple)
    assert np.count_nonzero(res_grad_p) == res_grad_p.size


@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic_input_x_type_support():
    """
    Feature: bernoulli function
    Description: test the type that input_x support: Tensor
    Expectation: run success
    """
    array_x = np.random.random(size=(15, 10))
    p = Tensor(np.random.random(size=(15, 10)))
    x = Tensor(array_x)
    bernoulli_dynamic = BernoulliDynamic()
    bernoulli_dynamic(x=x, p=p)


@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic_input_x_type_err():
    """
    Feature: bernoulli function
    Description: test case for input_x as an array
    Expectation: exception with TypeError
    """
    with pytest.raises(TypeError):
        array_x = np.random.random(size=(15, 26, 2, 8, 10))
        p = Tensor(np.random.random(size=(15, 26, 2, 8, 10)))
        bernoulli_dynamic = BernoulliDynamic()
        bernoulli_dynamic(x=array_x, p=p)


@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic_input_x_p_shape():
    """
    Feature: bernoulli function
    Description: test all the shape that input_x and input_p support (0D-7D)
    Expectation: run success
    """
    bernoulli_dynamic = BernoulliDynamic()

    x_1d = Tensor(np.random.random(size=10))
    x_2d = Tensor(np.random.random(size=(10, 9)))
    x_3d = Tensor(np.random.random(size=(10, 9, 8)))
    x_4d = Tensor(np.random.random(size=(10, 9, 8, 7)))
    x_5d = Tensor(np.random.random(size=(10, 9, 8, 7, 6)))
    x_6d = Tensor(np.random.random(size=(10, 9, 8, 7, 6, 5)))
    x_7d = Tensor(np.random.random(size=(10, 9, 8, 7, 6, 5, 4)))

    bernoulli_dynamic(x=x_1d, p=x_1d)
    bernoulli_dynamic(x=x_2d, p=x_2d)
    bernoulli_dynamic(x=x_3d, p=x_3d)
    bernoulli_dynamic(x=x_4d, p=x_4d)
    bernoulli_dynamic(x=x_5d, p=x_5d)
    bernoulli_dynamic(x=x_6d, p=x_6d)
    bernoulli_dynamic(x=x_7d, p=x_7d)


@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic_input_x_data_type():
    """
    Feature: bernoulli function
    Description: test all the data types that input_x should support
    Expectation: run success
    """
    bernoulli_dynamic = BernoulliDynamic()
    x_1 = Tensor(np.random.random(size=(4, 8, 12, 16)), dtype=mn.int8)
    x_2 = Tensor(np.random.random(size=(4, 8, 12, 16)), dtype=mn.int16)
    x_3 = Tensor(np.random.random(size=(4, 8, 12, 16)), dtype=mn.int32)
    x_4 = Tensor(np.random.random(size=(4, 8, 12, 16)), dtype=mn.int64)
    x_5 = Tensor(np.random.random(size=(4, 8, 12, 16)), dtype=mn.uint8)
    x_6 = Tensor(np.random.random(size=(4, 8, 12, 16)), dtype=mn.float32)
    x_7 = Tensor(np.random.random(size=(4, 8, 12, 16)), dtype=mn.float64)
    p = Tensor(np.random.random(size=(4, 8, 12, 16)), dtype=mn.float32)

    bernoulli_dynamic(x=x_1, p=p)
    bernoulli_dynamic(x=x_2, p=p)
    bernoulli_dynamic(x=x_3, p=p)
    bernoulli_dynamic(x=x_4, p=p)
    bernoulli_dynamic(x=x_5, p=p)
    bernoulli_dynamic(x=x_6, p=p)
    bernoulli_dynamic(x=x_7, p=p)


@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic_input_x_data_type_err():
    """
    Feature: bernoulli function
    Description: test datatype of input_x as Tensor[Float16]
    Expectation: Exception with TypeError
    """
    try:
        bernoulli_dynamic = BernoulliDynamic()
        x = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float16)
        p = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float32)
        bernoulli_dynamic(x=x, p=p)
    except TypeError as err:
        assert 'must be a type of { Tensor[Bool], Tensor[Int16], Tensor[Int8], Tensor[Int32], Tensor[Int64], ' \
               'Tensor[UInt8], Tensor[Float32], Tensor[Float64],}' in str(err)


@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic_input_p_type_support():
    """
    Feature: bernoulli function
    Description: test all the types that input_p should support: Tensor[Float]
    Expectation: run success
    """
    bernoulli_dynamic = BernoulliDynamic()
    x = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float32)
    p = x
    bernoulli_dynamic(x=x, p=p)


@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic_input_p_type_err():
    """
    Feature: bernoulli function
    Description: test case data type pf input_p as an int
    Expectation: exception with TypeError
    """
    try:
        bernoulli_dynamic = BernoulliDynamic()
        x = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float32)
        p = Tensor(np.ones(10))
        bernoulli_dynamic(x=x, p=p)
    except TypeError as err:
        assert 'must be a type of { Float32, Float64,}' in str(err)


@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic_input_p_data_type_support():
    """
    Feature: bernoulli function
    Description: Test all the data types that input_p should support: float, Tensor[float32],float[64]
    Expectation: run success
    """
    bernoulli_dynamic = BernoulliDynamic()
    p_1 = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float32)
    p_2 = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float64)

    bernoulli_dynamic(x=p_1, p=p_1)
    bernoulli_dynamic(x=p_2, p=p_2)


@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic_input_p_data_type_err():
    """
    Feature: bernoulli function
    Description: test data type of input_p as Tensor[float16]
    Expectation: exception with TypeError
    """
    try:
        bernoulli_dynamic = BernoulliDynamic()
        x = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float32)
        p = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float16)
        bernoulli_dynamic(x=x, p=p)
    except TypeError as err:
        assert "must be a type of { Tensor[Float32], Tensor[Float64],}" in str(err)


@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic_input_p_broadcast():
    """
    Feature: bernoulli function
    Description: test case for the broadcast of input_p
    Expectation: run success
    """
    bernoulli_dynamic = BernoulliDynamic()
    x = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float32)

    p_1 = Tensor(np.random.random(size=10), dtype=mn.float32)
    p_2 = Tensor(np.random.random(size=(8, 10)), dtype=mn.float32)
    p_3 = Tensor(np.random.random(size=(2, 8, 10)), dtype=mn.float32)
    p_4 = Tensor(np.random.random(size=(26, 2, 8, 10)), dtype=mn.float32)

    bernoulli_dynamic(x=x, p=p_1)
    bernoulli_dynamic(x=x, p=p_2)
    bernoulli_dynamic(x=x, p=p_3)
    bernoulli_dynamic(x=x, p=p_4)


@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic_input_p_broadcast_err():
    """
    Feature: bernoulli function
    Description: test case when input_p can not broadcast to have the same shape of input_x
    Expectation: exception with an error
    """
    try:
        bernoulli_dynamic = BernoulliDynamic()
        x = Tensor(np.random.random(size=(15, 26, 2, 8, 10)), dtype=mn.float32)
        p = Tensor(np.random.random(size=(2, 8)), dtype=mn.float32)
        bernoulli_dynamic(x=x, p=p)
    except RuntimeError as err:
        assert ' cannot be broadcast to the shape of input x' in str(err)


@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic_attr_value_support():
    """
    Feature: bernoulli function
    Description: test values that seed support: a non-negative integer
    Expectation: run success
    """
    array_x = np.random.random(size=(15, 26, 2, 8, 10))
    x = Tensor(array_x)
    bernoulli = F.bernoulli
    test_dynamic = inner.GpuConvertToDynamicShape()
    x = test_dynamic(x)
    bernoulli(x=x, seed=0)
    bernoulli(x=x, seed=1)
    bernoulli(x=x, seed=10)


@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic_attr_value_err():
    """
    Feature: bernoulli function
    Description: test case for seed as a negative integer
    Expectation: exception with ValueError
    """
    try:
        array_x = np.random.random(size=(15, 26, 2, 8, 10))
        x = Tensor(array_x)
        bernoulli = F.bernoulli
        test_dynamic = inner.GpuConvertToDynamicShape()
        x = test_dynamic(x)
        bernoulli(x=x, seed=-10)
    except ValueError as err:
        assert 'must be -1 or a non-negative integer' in str(err)


@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic_attr_type_support():
    """
    Feature: bernoulli function
    Description: test the type that seed support: int
    Expectation: run success
    """
    array_x = np.random.random(size=(15, 26, 2, 8, 10))
    x = Tensor(array_x)
    bernoulli = F.bernoulli
    test_dynamic = inner.GpuConvertToDynamicShape()
    x = test_dynamic(x)
    bernoulli(x=x, seed=10100)


@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic_attr_type_err():
    """
    Feature: bernoulli function
    Description: test case for seed as a float
    Expectation: exception with TypeError
    """
    try:
        array_x = np.random.random(size=(15, 26, 2, 8, 10))
        x = Tensor(array_x)
        bernoulli = F.bernoulli
        test_dynamic = inner.GpuConvertToDynamicShape()
        x = test_dynamic(x)
        bernoulli(x=x, seed=1.5)
    except TypeError as err:
        assert "should be 'int'" in str(err)


@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_bernoulli_dynamic_attr_default_value():
    """
    Feature: bernoulli function
    Description: test if the default value of seed is -1
    Expectation: run success
    """
    x = Tensor(np.random.random(size=(15, 26, 2, 8, 10)))
    p = Tensor(np.random.random(size=(15, 26, 2, 8, 10)))

    bernoulli_1 = BernoulliDynamic()
    output1 = bernoulli_1(x=x, p=p)
    time.sleep(1)
    bernoulli_2 = BernoulliDynamic()
    output2 = bernoulli_2(x=x, p=p)

    res = output1 == output2
    res_array = res.asnumpy()
    assert np.count_nonzero(res_array) != res_array.size
