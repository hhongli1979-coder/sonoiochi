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
import numpy as np
from mindspore import Tensor, mint
from mindspore._c_expression import NoFallbackGuard
from tests.mark_utils import arg_mark

class DTensor(Tensor):
    def __fallback__(cls, func, args={}, kwargs=None):
        print("In fallback, func:", type(func), flush=True)
        if kwargs is None:
            kwargs = {}

        with NoFallbackGuard():
            return DTensor(func(*args, **kwargs))

@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_pynative_fallback():
    """
    Feature: Pynative fallback
    Description: Test pynative fallback
    Expectation: run success
    """

    x = DTensor(Tensor([1,1,1]))
    y = x.add(x)
    assert np.allclose(y.asnumpy(), np.array([2,2,2]))
    # z = y.reshape(3,1) # NOT SUPPORT YET!
    z = y.reshape((3,1))
    assert np.allclose(z.asnumpy(), np.array([[2],[2],[2]]))
    # call tensor overload api.
    w = z + 1
    assert np.allclose(w.asnumpy(), np.array([[3],[3],[3]]))

    a = mint.sin(w)
    assert np.allclose(a.asnumpy(), np.sin(np.array([[3],[3],[3]])))
