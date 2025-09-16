# Copyright 2025 Huawei Technologies Co., Ltd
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
import os
import pytest
import numpy as np
import mindspore as ms
from mindspore import mutable
from mindspore import jit, ops
from mindspore import Tensor, Parameter, nn
from mindspore.nn import Cell
from tests.mark_utils import arg_mark

@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_remote_ops_gradient_to_device():
    """
    Feature: Remote memory base operator
    Description: Base scene.
    Expectation: No Exception.
    """

    @jit
    def foo(x):
        ret = ops.auto_generate.GradientToDevice()(x,x,None,False)
        return ret
    x = Tensor([1, 2, 3, 4], dtype=ms.int32)
    ret = foo(x)
    assert np.all(ret.asnumpy() == np.array((1, 2, 3, 4)))
@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_remote_ops_gradient_to_device_and_rule():
    """
    Feature: Remote memory base operator
    Description: Base scene.
    Expectation: No Exception.
    """

    @jit
    def foo(x):
        x = ops.relu(x)
        y = ops.auto_generate.GradientToDevice()(x,x,None,False)
        return y
    x = Tensor([1, 2, 3, 4], dtype=ms.int32)
    ret = foo(x)
    assert np.all(ret.asnumpy() == np.array((1, 2, 3, 4)))
@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_remote_ops_gradient_to_device_and_pow():
    """
    Feature: Remote memory base operator
    Description: Base scene.
    Expectation: No Exception.
    """

    @jit
    def foo(x,y):
        pow = ops.Pow()
        p = pow(x,y)
        ret = ops.auto_generate.GradientToDevice()(x,p,None,False)
        return ret
    x = Tensor([1, 2, 4], dtype=ms.int32)
    y = 3
    ret = foo(x,y)
    assert np.all(ret.asnumpy() == np.array((1, 2, 4)))
@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_remote_ops_gradient_to_device_and_tanh():
    """
    Feature: Remote memory base operator
    Description: Base scene.
    Expectation: No Exception.
    """

    @jit
    def foo(x):
        tanh = nn.Tanh()
        y = tanh(x)
        ret = ops.auto_generate.GradientToDevice()(x,y,None,False)
        return ret
    x = Tensor(np.array([1, 2, 3, 2, 1]), ms.float16)
    ret = foo(x)
    assert np.all(ret.asnumpy() == np.array((1, 2, 3, 2, 1)))
@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_remote_ops_gradient_to_device_and_elu():
    """
    Feature: Remote memory base operator
    Description: Base scene.
    Expectation: No Exception.
    """

    @jit
    def foo(x):
        y = ops.elu(x)
        ret = ops.auto_generate.GradientToDevice()(x,y,None,False)
        return ret
    x = Tensor(np.array([[-1.0, 4.0, -8.0], [2.0, -5.0, 9.0]]), ms.float32)
    ret = foo(x)
    assert np.all(ret.asnumpy() == np.array(((-1.0, 4.0, -8.0),(2.0, -5.0, 9.0))))