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
''' test resolve of side effect in pijit '''
import pytest
from mindspore import jit, Tensor
from mindspore._c_expression import get_code_extra
import dis

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize("x", [Tensor([1]), Tensor([1])])
def test_store_subscr_side_effect_1(x):
    """
    Feature: STORE SUBSCR + HAS_ARGS
    Description: wipe out graph_break in store subscr has args
    Expectation: no exception
    """
    @jit(mode="PIJit", jit_config={"kEnableEliminateUnusedOperation": True, "loop_unrolling": True,
                                   "kEnableGeneratorExpressionToTuple": True})
    def func(x):
        x[0] = Tensor([1, 2])
        x[1] = Tensor([1, 2])
    return x
    jcr = get_code_extra(func)
    new_code = jcr["code"]["compiled_code_"]

    for i in dis.get_instructions(new_code):
        if i.opname == "STORE_SUBSCR":
            flag = True
    assert flag

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize("x", [Tensor([1]), Tensor([1])])
def test_store_subscr_side_effect_2(x):
    """
    Feature: Test STORE SUBSCR + OPERATION
    Description: wipe out graph_break in store subscr has args
    Expectation: no exception
    """
    @jit(mode="PIJit", jit_config={"kEnableEliminateUnusedOperation": True, "loop_unrolling": True,
                                   "kEnableGeneratorExpressionToTuple": True})
    def func(x):
        x[0] += 1
        return x
    jcr = get_code_extra(func)
    new_code = jcr["code"]["compiled_code_"]

    for i in dis.get_instructions(new_code):
        if i.opname == "STORE_SUBSCR":
            flag = True
    assert flag

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_store_subscr_side_effect_3():
    """
    Feature: STORE_SUBSCR + NO_ARGS + OPERATION
    Description: wipe out graph_break in store subscr no args
    Expectation: no exception
    """
    @jit(mode="PIJit", jit_config={"kEnableEliminateUnusedOperation": True, "loop_unrolling": True,
                                   "kEnableGeneratorExpressionToTuple": True})
    def func():
        x = [Tensor([1]), Tensor([1])]
        x[0] = Tensor([1, 2])
        return x
    jcr = get_code_extra(func)
    new_code = jcr["code"]["compiled_code_"]

    for i in dis.get_instructions(new_code):
        if i.opname == "STORE_SUBSCR":
            flag = True
    assert flag
