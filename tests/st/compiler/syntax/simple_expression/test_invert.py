# Copyright 2021-2023 Huawei Technologies Co., Ltd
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
""" test syntax for logic expression """

import pytest
import mindspore as ms
import mindspore.nn as nn
from mindspore import context
from mindspore import Tensor, context
from mindspore.common.api import jit
from mindspore._c_expression import jit_mode_pi_enable, jit_mode_pi_disable, get_code_extra
from tests.mark_utils import arg_mark

context.set_context(mode=context.GRAPH_MODE)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_invert_operation_int():
    """
    Feature: simple expression
    Description: test invert operator.
    Expectation: No exception
    """
    class InvertNet(nn.Cell):
        @jit(mode="PIJit")
        def construct(self, x):
            return ~x
        
    context.set_context(mode=context.PYNATIVE_MODE)
    invert = InvertNet()
    x1 = 1
    jit_mode_pi_disable()
    pynative_x1 = invert(x1)
    jit_mode_pi_enable()
    pijit_x1 = invert(x1)
    jcr = get_code_extra(InvertNet.construct.__wrapped__)
    assert jcr["break_count_"] == 0
    assert pynative_x1 == pijit_x1
    jit_mode_pi_disable()


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_invert_operation_bool():
    """
    Feature: simple expression
    Description: test invert operator.
    Expectation: No exception
    """
    class InvertNet(nn.Cell):
        @jit(mode="PIJit")
        def construct(self, x):
            return ~x
        
    context.set_context(mode=context.PYNATIVE_MODE)
    invert = InvertNet()
    x1=True
    x2=False
    jit_mode_pi_disable()
    pynative_x1 = invert(x1)
    pynative_x2 = invert(x2)
    jit_mode_pi_enable()
    pijit_x1 = invert(x1)
    pijit_x2 = invert(x2)
    jcr = get_code_extra(InvertNet.construct.__wrapped__)
    assert jcr["break_count_"] == 0
    assert pynative_x1 == pijit_x1
    assert pynative_x2 == pijit_x2
    jit_mode_pi_disable()


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_invert_operation_tensor():
    """
    Feature: simple expression
    Description: test invert operator.
    Expectation: No exception
    """
    class InvertNet(nn.Cell):
        @jit(mode="PIJit")
        def construct(self, x):
            return ~x
        
    context.set_context(mode=context.PYNATIVE_MODE)
    invert = InvertNet()
    x1 = Tensor([1,2,3,4])
    jit_mode_pi_disable()
    pynative_x1 = invert(x1)
    jit_mode_pi_enable()
    pijit_x1 = invert(x1)
    jcr = get_code_extra(InvertNet.construct.__wrapped__)
    assert jcr["break_count_"] == 0
    ret = pynative_x1 == pijit_x1
    assert ms.ops.all(ret).item()
    jit_mode_pi_disable()

@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_invert_operation_tensor_bool():
    """
    Feature: simple expression
    Description: test invert operator.
    Expectation: No exception
    """
    class InvertNet(nn.Cell):
        @jit(mode="PIJit")
        def construct(self, x):
            return ~x
        
    context.set_context(mode=context.PYNATIVE_MODE)
    invert = InvertNet()
    x1 = Tensor(["True", "False"])
    jit_mode_pi_disable()
    pynative_x1 = invert(x1)
    jit_mode_pi_enable()
    pijit_x1 = invert(x1)
    jcr = get_code_extra(InvertNet.construct.__wrapped__)
    assert jcr["break_count_"] == 0
    ret = pynative_x1 == pijit_x1
    assert ms.ops.all(ret).item()
    jit_mode_pi_disable()


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_invert_operation_float():
    """
    Feature: simple expression
    Description: test invert operator.
    Expectation: No exception
    """
    class InvertNet(nn.Cell):
        @jit(mode="PIJit")
        def construct(self, x):
            return ~x
        
    context.set_context(mode=context.PYNATIVE_MODE)
    invert = InvertNet()
    x = 1.1
    jit_mode_pi_enable()
    with pytest.raises(TypeError) as err:
        invert(x)
    jcr = get_code_extra(InvertNet.construct.__wrapped__)
    assert jcr["break_count_"] == 0
    assert "bad operand type for unary ~:" in str(err)
    jit_mode_pi_disable()




# class Net(nn.Cell):
#     def __init__(self):
#         super(Net, self).__init__()
#         self.m = 1

#     def construct(self, x):
#         return ~x


# @arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
# def test_invert():
#     """
#     Feature: simple expression
#     Description: test invert operator.
#     Expectation: No exception
#     """
#     with pytest.raises(TypeError) as err:
#         net = Net()
#         ret = net(1)
#         print(ret)
#     assert "Failed calling LogicalNot with" in str(err.value)
