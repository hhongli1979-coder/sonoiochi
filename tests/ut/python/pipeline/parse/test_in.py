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
""" test_abs """
from mindspore import context, ms_function, nn

# pylint: disable=R0124
context.set_context(mode=context.GRAPH_MODE)


def test_if_in_str1():
    """
    Feature: support if ... in ...
    Description: Test if ... in a string
    Expectation: No exception.
    """

    @ms_function
    def in_str1():
        if "a" in "abc":
            return 2
        return 1

    res = in_str1()
    assert res == 2


def test_if_in_str2():
    """
    Feature: support if ... in ...
    Description: Test if ... in a string
    Expectation: No exception.
    """

    @ms_function
    def in_str2():
        s = "abc"
        if "" in s:
            return 2
        return 1

    res = in_str2()
    assert res == 2


def test_if_in_str3():
    """
    Feature: support if ... in ...
    Description: Test if ... in a string
    Expectation: No exception.
    """

    @ms_function
    def in_str3():
        a = "a"
        if a in "":
            return 2
        return 1

    res = in_str3()
    assert res == 1


def test_if_in_str4():
    """
    Feature: support if ... in ...
    Description: Test if ... in a string
    Expectation: No exception.
    """

    @ms_function
    def in_str4():
        empty1 = ""
        empty2 = ""
        if empty1 in empty2:
            return 2
        return 1

    res = in_str4()
    assert res == 2


def test_if_not_in_str1():
    """
    Feature: support if ... in ...
    Description: Test if ... not in a string
    Expectation: No exception.
    """

    @ms_function
    def in_str5():
        if "a" not in "abc":
            return 2
        return 1

    res = in_str5()
    assert res == 1


def test_if_not_in_str2():
    """
    Feature: support if ... in ...
    Description: Test if ... not in a string
    Expectation: No exception.
    """

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.s = "abc"

        def construct(self):
            if "a" not in self.s:
                return 2
            return 1

    net = Net()
    res = net()
    assert res == 1
