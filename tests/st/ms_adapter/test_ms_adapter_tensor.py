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
""" test MSAdapter. """

import numpy as np
import mindspore as ms
from mindspore.common import dtype as mstype
from .ms_adapter_api import Tensor, Parameter
from .adapter_convert_object import adapter_convert_map


ms.context.set_context(mode=ms.context.GRAPH_MODE)


adapter_config = {"Tensor": Tensor, "Parameter": Parameter, "convert_object_map": adapter_convert_map}
ms.set_adapter_config(adapter_config)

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
  assert func(x) == 21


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


def test_tensor_isinstance():
  @ms.jit
  def func(x):
    a = isinstance(x, Tensor)
    x.cast_to_ms_tensor()
    b = isinstance(x, Tensor)
    x.cast_to_adapter_tensor()
    c = isinstance(x, Tensor)
    return a, b, c
  
  x = Tensor(1)
  out = func(x)
  assert out[0]
  assert not out[1]
  assert out[2]


def test_multitype_ops_mul():
  @ms.jit
  def func(x, y):
    return x * y

  out_adapter = func(Tensor(1), Tensor(2))
  out_ms = func(ms.Tensor(1), ms.Tensor(2))
  assert isinstance(out_adapter, Tensor)
  assert not isinstance(out_ms, Tensor) and isinstance(out_ms, ms.Tensor)


def test_builtin_round():
  @ms.jit
  def func(x):
    return round(x)

  out_adapter = func(Tensor(np.array([0.1, 4.51, 9.9]), mstype.float32))
  out_ms = func(ms.Tensor(np.array([0.1, 4.51, 9.9]), mstype.float32))
  assert isinstance(out_adapter, Tensor)
  assert not isinstance(out_ms, Tensor) and isinstance(out_ms, ms.Tensor)


def test_F_matmul():
  @ms.jit
  def func(x, y):
    return x @ y

  x = ms.Tensor(np.array([1, 2]), mstype.float32)
  y = ms.Tensor(np.array([1, 2]).T, mstype.float32)
  out_adapter = func(Tensor(x), Tensor(y))
  out_ms = func(x, y)
  assert isinstance(out_adapter, Tensor)
  assert not isinstance(out_ms, Tensor) and isinstance(out_ms, ms.Tensor)
