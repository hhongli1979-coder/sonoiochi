# Copyright 2024 Huawei Technologies Co., Ltd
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
""" test initializer in graph mode. """

from tests.mark_utils import arg_mark

import mindspore as ms
import mindspore.nn as nn
import mindspore.common.dtype as mstype
from mindspore.common.initializer import initializer, One, Tensor
from mindspore import context, jit

context.set_context(mode=context.GRAPH_MODE)

@arg_mark(plat_marks=['platform_ascend', 'platform_gpu'], level_mark='level0', card_mark='onecard',
          essential_mark='unessential')
def test_one1():
    """
    Feature: mindspore.common.initializer.One
    Description: test 'One' in graph mode.
    Expectation: No Expectation.
    """
    class Net(nn.Cell):
        def construct(self):
            t = One()
            return t

    net = Net()
    out = net()
    assert isinstance(out, ms.common.initializer.One)


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu'], level_mark='level0', card_mark='onecard',
          essential_mark='unessential')
def test_jit_forbidden_api_one2():
    """
    Feature: mindspore.common.initializer.One
    Description: test 'One' in graph mode.
    Expectation: No Expectation.
    """
    @jit
    def foo():
        t = One()
        return t

    out = foo()
    assert isinstance(out, ms.common.initializer.One)


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu'], level_mark='level0', card_mark='onecard',
          essential_mark='unessential')
def test_initializer1():
    """
    Feature: mindspore.common.initializer.initializer
    Description: test 'initializer' in graph mode.
    Expectation: No Expectation.
    """
    class Net(nn.Cell):
        def construct(self):
            t = initializer('ones', [1, 2, 3], mstype.float32)
            return t

    net = Net()
    out = net()
    assert isinstance(out, Tensor)


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu'], level_mark='level0', card_mark='onecard',
          essential_mark='unessential')
def test_jit_forbidden_api_initializer2():
    """
    Feature: mindspore.common.initializer.initializer
    Description: test jit forbidden api 'initializer' in graph mode.
    Expectation: No Expectation.
    """
    @jit
    def foo():
        t = initializer('ones', [1, 2, 3], mstype.float32)
        return t

    out = foo()
    assert isinstance(out, Tensor)


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu'], level_mark='level0', card_mark='onecard',
          essential_mark='unessential')
def test_fallback_tensor_with_init():
    """
    Feature: JIT Fallback
    Description: Test Tensor() with init in graph mode.
    Expectation: No Expectation.
    """
    @jit
    def foo():
        me_x = Tensor(shape=(1, 3), dtype=mstype.float32, init=One())
        return me_x

    out = foo()
    assert isinstance(out, Tensor)
