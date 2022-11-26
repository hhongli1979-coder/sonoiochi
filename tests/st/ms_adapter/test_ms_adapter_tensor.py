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
""" test MSAdapterTensor. """

import numpy as np
import mindspore as ms
from mindspore.common import dtype as mstype
from mindspore._c_expression import Tensor as Tensor_


ms.context.set_context(mode=ms.context.GRAPH_MODE)


class Tensor(ms.Tensor):
  def __init__(self, input_data=None, dtype=None, shape=None, init=None):
    super(Tensor, self).__init__(input_data=input_data, dtype=dtype, shape=shape, init=init)

  @property
  def size(self):
    return 10

  def method(self, x):
    return self + x + self.size


class Parameter(Tensor, ms.Parameter):
  def __init__(self, default_input, name=None, requires_grad=True, layerwise_parallel=False, parallel_optimizer=True):
    if isinstance(default_input, (Tensor_, Tensor)):
          Tensor_.__init__(self, default_input.dtype, default_input.shape)
    elif isinstance(default_input, int):
        Tensor_.__init__(self, mstype.int64, ())
    elif isinstance(default_input, float):
        Tensor_.__init__(self, mstype.float32, ())
    elif isinstance(default_input, (np.ndarray, list)):
        Tensor_.__init__(self, default_input)
    else:
        raise TypeError(f"The type of the argument 'default_input' must be in ['Tensor', 'int', 'float',"
                        f" 'numpy.ndarray', 'list']. But got type {type(default_input)}.")


ms.set_adapter_tensor(Tensor)
ms.set_adapter_parameter(Parameter)


def test_tensor_attr():
  @ms.jit
  def func(x):
    return x.size

  x = Tensor(1)
  assert func(x) == 10


def test_tensor_method():
  @ms.jit
  def func(x):
    return x.method(10)

  x = Tensor(1)
  out = func(x)
  assert out == 21


def test_tensor_convert_api():
  @ms.jit
  def func(x, y):
    a = x.size
    b = y.size
    x.cast_to_ms_tensor()
    y.cast_to_adapter_tensor()
    c = x.size
    d = y.size
    return x, y, a, b, c, d

  x = Tensor(1)
  y = ms.Tensor(1)
  out = func(x, y)
  assert isinstance(out[0], ms.Tensor)
  assert isinstance(out[1], Tensor)
  assert out[2] == 10
  assert out[3] == 1
  assert out[4] == 1
  assert out[5] == 10
