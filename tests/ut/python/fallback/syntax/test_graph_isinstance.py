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
"""test graph is_instance"""

import numpy as np

import mindspore.nn as nn
from mindspore import Tensor, CSRTensor, ms_function, context
from mindspore.ops import Primitive
from mindspore.ops import operations as P
from mindspore.ops import functional as F

context.set_context(mode=context.GRAPH_MODE)


class Net1(nn.Cell):

    def construct(self, x):
        return x


class Net2(nn.Cell):

    def construct(self, x):
        return x + 1


class NetCombine(Net1, Net2):

    def construct(self, x):
        return x + 2


def test_isinstance_x_cell_obj_base_type_cell():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be cell object and base type to be cell.
    Expectation: No exception.
    """
    net = Net1()

    @ms_function
    def foo():
        return isinstance(net, nn.Cell)

    assert foo()


def test_isinstance_x_cell_obj_base_type_cell_2():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be cell object and base type to be cell.
    Expectation: No exception.
    """
    net = Net1()

    @ms_function
    def foo():
        return isinstance(net, Net1)

    assert foo()


def test_isinstance_x_cell_obj_base_type_cell_3():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be cell object and base type to be cell.
    Expectation: No exception.
    """
    net = Net1()

    @ms_function
    def foo():
        return isinstance(net, Net2)

    assert not foo()


def test_isinstance_x_cell_obj_base_type_cell_4():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be cell object and base type to be cell.
    Expectation: No exception.
    """
    net = Net1()

    @ms_function
    def foo():
        return isinstance(net, NetCombine)

    assert not foo()


def test_isinstance_x_cell_obj_base_type_csr_tensor():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be cell object and base type to be CSRTensor.
    Expectation: No exception.
    """
    net = Net1()

    @ms_function
    def foo():
        return isinstance(net, CSRTensor)

    assert not foo()


def test_isinstance_x_cell_obj_base_type_tuple():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be cell object and base type to be tuple.
    Expectation: No exception.
    """
    net = Net1()

    @ms_function
    def foo():
        return isinstance(net, (Net1, int, np.ndarray))

    assert foo()


def test_isinstance_x_cell_obj_base_type_tuple_2():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be cell object and base type to be tuple.
    Expectation: No exception.
    """
    net = Net1()

    @ms_function
    def foo():
        return isinstance(net, (Net2, int, np.ndarray))

    assert not foo()


def test_isinstance_x_cell_obj_base_type_tuple_3():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be cell object and base type to be tuple.
    Expectation: No exception.
    """
    net = Net1()

    @ms_function
    def foo():
        return isinstance(net, (Net1, int, np.ndarray, CSRTensor))

    assert foo()


def test_isinstance_x_cell_obj_base_type_tuple_4():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be cell object and base type to be tuple.
    Expectation: No exception.
    """
    net = Net1()

    @ms_function
    def foo():
        return isinstance(net, (Net2, int, np.ndarray, CSRTensor))

    assert not foo()


def test_isinstance_x_primitive_obj_base_type_primitive():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be primitive object and base type to be primitive.
    Expectation: No exception.
    """

    @ms_function
    def foo():
        return isinstance(P.Add(), Primitive) and isinstance(P.Add(), P.Add)

    assert foo()


def test_isinstance_x_primitive_obj_base_type_primitive_2():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be primitive object and base type to be primitive.
    Expectation: No exception.
    """

    @ms_function
    def foo():
        return isinstance(P.Add(), (Primitive, np.ndarray, int)) and isinstance(P.Add(), (P.Add, Net2, float))

    assert foo()


def test_isinstance_x_primitive_obj_base_type_primitive_3():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be primitive object and base type to be primitive.
    Expectation: No exception.
    """

    @ms_function
    def foo():
        return isinstance(Primitive("test"), Primitive)

    assert foo()


def test_isinstance_x_primitive_obj_base_type_primitive_4():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be primitive object and base type to be primitive.
    Expectation: No exception.
    """

    @ms_function
    def foo():
        return isinstance(Primitive("test"), (Primitive, CSRTensor))

    assert foo()


def test_isinstance_x_external_obj():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be external object which need to use fallback.
    Expectation: No exception.
    """

    @ms_function
    def foo():
        return isinstance(np.array(1), np.ndarray)

    assert foo()


def test_isinstance_x_external_obj_2():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be external object which need to use fallback.
    Expectation: No exception.
    """

    @ms_function
    def foo():
        return isinstance(np.array(1), list)

    assert not foo()


def test_isinstance_x_external_obj_3():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be external object which need to use fallback.
    Expectation: No exception.
    """

    @ms_function
    def foo():
        return isinstance(np.array(1), (list, np.ndarray, Tensor, CSRTensor))

    assert foo()


def test_isinstance_x_tensor():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be tensor.
    Expectation: No exception.
    """

    @ms_function
    def foo(x):
        return isinstance(x, (list, np.ndarray, Tensor, CSRTensor))

    x = Tensor(1)
    assert foo(x)


def test_isinstance_x_tensor_2():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be tensor.
    Expectation: No exception.
    """

    @ms_function
    def foo():
        return isinstance(Tensor(1), (list, np.ndarray, Tensor, CSRTensor))

    assert foo()


def test_isinstance_x_tensor_3():
    """
    Feature: Graph isinstance.
    Description: Graph isinstance support x to be tensor.
    Expectation: No exception.
    """

    @ms_function
    def foo():
        a = Tensor(np.array([4.0, 5.0, 6.0]).astype(np.float32))
        return isinstance(F.sin(a), (list, np.ndarray, Tensor, CSRTensor))

    assert foo()
