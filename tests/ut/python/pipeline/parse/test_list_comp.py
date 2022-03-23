# Copyright 2021 Huawei Technologies Co., Ltd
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
""" test ListComp and GeneratorExp """
import pytest
import numpy as np

from mindspore import context, ms_function, Tensor, dtype


@ms_function
def get_list_comp_1():
    l = [x for x in range(1, 6)]
    return l


@ms_function
def get_list_comp_2():
    l = [x * x for x in range(1, 6)]
    return l


@ms_function
def get_list_comp_3():
    l = [x * x for x in range(1, 11) if x % 2 == 0]
    return l


@ms_function
def get_list_comp_4():
    l = [x * x for x in range(1, 11) if x > 5 if x % 2 == 0]
    return l


@ms_function
def get_list_comp_5():
    # Create a ListComp with multiple comprehension.
    l = [y for x in ((1, 2), (3, 4), (5, 6)) for y in x]  # [1, 2, 3, 4, 5, 6]
    return l


@ms_function
def get_list_comp_6():
    # Create a ListComp with multiple comprehension.
    # only support using the target of last comprehension to generate list
    # python result is:[(1, 2), (1, 2, 1, 2), (3, 4, 3, 4, 3, 4), (3, 4, 3, 4, 3, 4, 3, 4)]
    l = [y * x for x in ((1, 2), (3, 4)) for y in x]
    return l


@ms_function
def get_generator_exp_1():
    t = (x for x in range(1, 6))
    return t


@ms_function
def get_generator_exp_2():
    t = (x * x for x in range(1, 11) if x > 5 if x % 2 == 0)
    return t


def gen_list_tensor(t):
    return t, t + 1, t + 2, t + 3, t + 4


@ms_function()
def gen_tensor_list_by_for(t):
    sources = []
    list_tensor = gen_list_tensor(t)
    for fx in list_tensor:
        sources.append(fx[1])
    return sources


@ms_function()
def gen_tensor_list_by_list_comp(t):
    list_tensor = gen_list_tensor(t)
    sources = [fx[1] for fx in list_tensor]
    return sources


def test_list_comp():
    context.set_context(mode=context.GRAPH_MODE)
    assert get_list_comp_1() == (1, 2, 3, 4, 5)
    assert get_list_comp_2() == (1, 4, 9, 16, 25)
    assert get_list_comp_3() == (4, 16, 36, 64, 100)
    assert get_list_comp_4() == (36, 64, 100)
    assert get_list_comp_5() == (1, 2, 3, 4, 5, 6)
    with pytest.raises(NameError) as ex:
        get_list_comp_6()
    assert "The name 'x' is not defined" in str(ex.value)
    assert get_generator_exp_1() == (1, 2, 3, 4, 5)
    assert get_generator_exp_2() == (36, 64, 100)

    t0 = Tensor(np.zeros((2, 2, 2), np.int), dtype.int32)
    out_0 = gen_tensor_list_by_for(t0)
    out_1 = gen_tensor_list_by_list_comp(t0)
    assert len(out_0) == len(out_1)
    for i, x in enumerate(out_0):
        assert np.all(x.asnumpy() == out_1[i].asnumpy())
