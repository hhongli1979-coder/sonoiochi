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
import mindspore as ms
from mindspore import Tensor, mint, Parameter
from mindspore._c_expression import NoFallbackGuard
from tests.mark_utils import arg_mark

class Layout():
    pass

class DTensor(Tensor):
    def __new__(cls, local_tensor, layout):
        t = Tensor._make_subclass(cls, local_tensor)
        t._local_tensor = local_tensor
        t._layout = layout
        return t

    def __init__(self, local_tensor, layout):
        # skip init. Tensor is created by Tensor._make_subclass in __new__.
        pass

    def asnumpy(self):
        return self._local_tensor.asnumpy()

    def __fallback__(cls, func, args={}, kwargs=None):
        def wrap_dtensor(x):
            if isinstance(x, Tensor):
                return DTensor(x, Layout())
            elif isinstance(x, (tuple, list)):
                return type(x)(wrap_dtensor(item) for item in x)
            else:
                return x

        print("In DTensor fallback, func:", func.name, flush=True)
        if kwargs is None:
            kwargs = {}

        new_args = [arg._local_tensor if isinstance(arg, Tensor) else arg for arg in args]
        with NoFallbackGuard():
            return wrap_dtensor(func(*new_args, **kwargs))

class DParameter(Parameter):
    def __fallback__(cls, func, args={}, kwargs=None):
        print("In DParameter fallback, func:", type(func), flush=True)
        if kwargs is None:
            kwargs = {}

        with NoFallbackGuard():
            return DParameter(func(*args, **kwargs))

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

    x = DTensor(Tensor([1,1,1]), Layout())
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


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_pynative_fallback_with_primitive_attribute():
    """
    Feature: Pynative fallback
    Description: Test pynative fallback
    Expectation: run success
    """

    x = DTensor(Tensor([1,1,1,1]), Layout())
    y = ms.ops.Split(axis=0, output_num=2)(x)
    assert len(y) == 2
    assert np.allclose(y[0].asnumpy(), np.array([1,1]))
    assert np.allclose(y[1].asnumpy(), np.array([1,1]))

    y0 = ms.ops.cast(y[0], ms.float32)
    assert np.allclose(y0.asnumpy(), np.array([1.0, 1.0]))
    y1 = y[1].to(ms.float32)
    assert np.allclose(y1.asnumpy(), np.array([1.0, 1.0]))

@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_pynative_parameter_fallback():
    """
    Feature: Pynative fallback
    Description: Test pynative fallback
    Expectation: run success
    """

    x = DParameter(Tensor([1,1,1]))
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
