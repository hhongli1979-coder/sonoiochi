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

from mindspore._extends.parse import trope as T
from mindspore._extends.parse import standard_method as M
from mindspore._extends.parse.resources import convert_object_map
from mindspore.ops import functional as F
from mindspore.ops.composite import multitype_ops
from .ms_adapter_api import Tensor


# multitype_ops
@multitype_ops.mul.register("Tensor", "Tensor")
def _mul_tensor(x, y):
  out = F.tensor_mul(x, y)
  if isinstance(x, Tensor) and isinstance(y, Tensor):
    out.cast_to_adapter_tensor()
  return out

# standard_method
def adapter_round(x):
  out = M.ms_round(x)
  if isinstance(x, Tensor):
    out.cast_to_adapter_tensor()
  return out

# F.xxx
def matmul_func(x, y):
  out = F.matmul(x, y)
  if isinstance(x, Tensor) and isinstance(y, Tensor):
    out.cast_to_adapter_tensor()
  return out

# Do not affect the original map.
adapter_convert_map = convert_object_map.copy()
adapter_convert_map[T.mul] = multitype_ops.mul
adapter_convert_map[T.round] = adapter_round
adapter_convert_map[T.matmul] = matmul_func
