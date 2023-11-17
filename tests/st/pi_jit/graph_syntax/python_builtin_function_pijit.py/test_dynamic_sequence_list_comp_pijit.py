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
"""test ListComprehension for dynamic sequence in graph mode"""
import pytest
from mindspore.common import mutable
from mindspore import jit, nn, Tensor
from mindspore import context


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_dynamic_sequence_list_comp_2():
    """
    Feature: ListComprehension with dynamic length sequence.
    Description: support dynamic length sequence as the input of ListComprehension
    Expectation: No exception.
    """
    @jit(mode="PIJit")
    def foo(x):
        out = [i + 1 for i in x]
        return out

    context.set_context(mode=context.PYNATIVE_MODE)
    x = mutable((100, 200, 300, 400), True)
    res = foo(x)
    assert res == [101, 201, 301, 401]


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_dynamic_sequence_list_comp_3():
    """
    Feature: ListComprehension with dynamic length sequence.
    Description: support dynamic length sequence as the input of ListComprehension
    Expectation: No exception.
    """
    class InnerClass(nn.Cell):
        @jit(mode="PIJit")
        def construct(self, x):
            x = [i for i in range(len(x))]
            return x

    context.set_context(mode=context.PYNATIVE_MODE)
    net = InnerClass()
    res = net(mutable([Tensor(1), Tensor(2), Tensor(3), Tensor(4)], True))
    assert res == [0, 1, 2, 3]
