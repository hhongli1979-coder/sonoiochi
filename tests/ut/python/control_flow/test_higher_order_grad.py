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
import mindspore as ms
from mindspore import Tensor
import mindspore.ops.functional as F


def test_third_grad_power():
    """
    Feature: Higher order grad.
    Description: Third order grad.
    Expectation: Compile success to generate the funcgraph.
    """

    def power(x, n):
        r = Tensor(1)
        while n > 0:
            n = n - 1
            r = r * x
        return r

    ms.context.set_context(mode=ms.context.GRAPH_MODE, precompile_only=True)
    x = Tensor(5)
    n = Tensor(3)
    grad1 = F.grad(power)
    grad2 = F.grad(grad1)
    grad3 = F.grad(grad2)
    grad3(x, n)
