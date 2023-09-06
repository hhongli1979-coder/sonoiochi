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
""" test fallback control flow."""
from mindspore import jit, Tensor
import numpy as np

def test_while_in_if_3():
    """
    Feature: JIT Fallback
    Description: Test fallback with control flow.
    Expectation: No exception.
    """

    @jit(mode="PIJit")
    def control_flow_while():
        x = Tensor([7]).astype("int32")
        y = Tensor([0]).astype("int32")
        z = np.array([1])
        if z <= 1:
            while x >= Tensor([0]).astype("int32"):
                y += x
                x = Tensor([-1]).astype("int32")
        return y

    res = control_flow_while()
    assert res == 7
