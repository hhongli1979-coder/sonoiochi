# Copyright 2023 Huawei Technologies Co., Ltd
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

import pytest

import numpy as np

import mindspore.nn as nn
from mindspore import context, jit
from mindspore.common.parameter import Parameter
from mindspore.common.tensor import Tensor
import mindspore.ops as ops
import mindspore

context.set_context(mode=context.PYNATIVE_MODE)


class TestNoReturn(nn.Cell):
    def __init__(self):
        super(TestNoReturn, self).__init__()
        self.m = 1

    @jit(mode="PIJit")
    def construct(self, x, y):
        and_v = x * y
        and_v += 1


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_no_return():
    """
    Feature: simple expression
    Description: test has no return
    Expectation: No exception
    """
    net = TestNoReturn()
    x = Tensor(np.ones([2, 2], np.float))
    y = Tensor(np.zeros([2, 2], np.float))
    ret = net(x, y)
    assert not ret


class TestCompare(nn.Cell):
    @jit(mode="PIJit")
    def construct(self, x, y, z):
        return x > y > z


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_compare():
    """
    Feature: simple expression
    Description: test compare
    Expectation: No exception
    """
    net = TestCompare()
    x = Tensor([3])
    y = Tensor([2])
    z = Tensor([1])
    ret = net(x, y, z)
    assert ret


class TestMemberChange(nn.Cell):
    def __init__(self):
        super(TestMemberChange, self).__init__()
        self.t = Tensor(np.zeros([2, 2], np.float))

    @jit(mode="PIJit")
    def construct(self, x, y):
        self.t = x
        return x > y


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_member_changer():
    """
    Feature: simple expression
    Description: test class member
    Expectation: No exception
    """
    net = TestMemberChange()
    x = Tensor(np.ones([2, 2], np.float))
    y = Tensor(np.zeros([2, 2], np.float))
    ret = net(x, y)
    assert ret.all()


class TestAssignList(nn.Cell):
    def __init__(self):
        super(TestAssignList, self).__init__()
        self.m = 1

    @jit(mode="PIJit")
    def construct(self, x, y):
        [m, n] = [x, y]
        return m, n


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_assign_list():
    """
    Feature: simple expression
    Description: test assign
    Expectation: No exception
    """
    net = TestAssignList()
    ret = net([3, 1], 2)
    assert ret == ([3, 1], 2)


class TestParaDef(nn.Cell):
    def __init__(self):
        super(TestParaDef, self).__init__()
        self.m = 1

    @jit(mode="PIJit")
    def construct(self, x=1, y=1):
        ret = x + y
        return ret


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_para_def():
    """
    Feature: simple expression
    Description: test def graph
    Expectation: No exception
    """
    net = TestParaDef()
    ret = net(1, 2)
    assert ret == 3


class TestParameterNameNone(nn.Cell):
    def __init__(self):
        super(TestParameterNameNone, self).__init__()
        self.matmul = ops.MatMul()
        self.weight = Parameter(Tensor(np.ones((1, 2)), mindspore.float32), name=None, requires_grad=True)

    @jit(mode="PIJit")
    def construct(self, x):
        out = self.matmul(self.weight, x)
        return out


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_parameter_name_none():
    """
    Feature: simple expression
    Description: test parameter name
    Expectation: No exception
    """
    net = TestParameterNameNone()
    x = Tensor(np.ones((2, 1)), mindspore.float32)
    out = net(x)
    assert out.asnumpy() == [[2.0]]


class TestBranchReturn(nn.Cell):
    def __init__(self):
        super(TestBranchReturn, self).__init__()
        self.m = 1

    @jit(mode="PIJit")
    def construct(self, x):
        if x > 0:
            return x + 1
        return x


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_branch_return():
    """
    Feature: simple expression
    Description: test return in control flow
    Expectation: No exception
    """
    net = TestBranchReturn()
    out = net(1)
    assert out == 2


class TestArgsKwArgs(nn.Cell):
    def __init__(self):
        super(TestArgsKwArgs, self).__init__()
        self.m = 1

    @jit(mode="PIJit")
    def construct(self, *args, **kwargs):
        x = 0
        for v in args:
            x += v
        for _, v in kwargs.items():
            x += v
        return x


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_args_kwargs():
    """
    Feature: simple expression
    Description: test args and kwargs
    Expectation: No exception
    """
    net = TestArgsKwArgs()
    out = net(1, 2, 3, 4, k1=5, k2=6)
    assert out == 21


class TestArgs(nn.Cell):
    def __init__(self):
        super(TestArgs, self).__init__()
        self.m = 1

    @jit(mode="PIJit")
    def construct(self, x, *args):
        for v in args:
            x += v
        return x


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_args():
    """
    Feature: simple expression
    Description: test args
    Expectation: No exception
    """
    net = TestArgs()
    out = net(1, 2, 3, 4)
    assert out == 10
