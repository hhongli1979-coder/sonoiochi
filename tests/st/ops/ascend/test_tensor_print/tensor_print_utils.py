# Copyright 2020 Huawei Technologies Co., Ltd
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
import sys
import numpy as np

import mindspore
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
type_ = {'bool': mindspore.bool_, 'uint8': mindspore.uint8, 'int8': mindspore.int8, 'uint16': mindspore.uint16,
         'int16': mindspore.int16, 'uint32': mindspore.uint32, 'int32': mindspore.int32, 'uint64': mindspore.uint64,
         'int64': mindspore.int64, 'float16': mindspore.float16, 'float32': mindspore.float32,
         'float64': mindspore.float64}

def get_tensor(input_type, is_scalar):
    if is_scalar and input_type.find('bool') != -1:
        return Tensor(True, dtype=type_[input_type])
    if is_scalar and input_type.find('uint') != -1:
        return Tensor(1, dtype=type_[input_type])
    if is_scalar and input_type.find('int') != -1:
        return Tensor(-1, dtype=type_[input_type])
    if is_scalar and input_type.find('float') != -1:
        return Tensor(0.01, dtype=type_[input_type])
    if not is_scalar and input_type.find('bool') != -1:
        return Tensor(np.array([[True, False], [False, True]]), dtype=type_[input_type])
    if not is_scalar and input_type.find('uint') != -1:
        return Tensor(np.array([[1, 2, 3], [4, 5, 6]]), dtype=type_[input_type])
    if not is_scalar and input_type.find('int') != -1:
        return Tensor(np.array([[-1, 2, -3], [-4, 5, -6]]), dtype=type_[input_type])
    if not is_scalar and input_type.find('float') != -1:
        return Tensor(np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]), dtype=type_[input_type])
    return Tensor(False, np.bool)

class TensorPrint(nn.Cell):
    def __init__(self):
        super().__init__()
        self.print = P.Print()

    def construct(self, tensor):
        self.print(tensor)
        return tensor

def exec_print():
    #input_type = sys.argv[2]
    #tensor = get_tensor(input_type, sys.argv[1] == "scalar")
    input_type = sys.argv[1]
    tensor = get_tensor(input_type, True)
    #tensor = Tensor(np.array([[1, 2, 3], [4, 5, 6]]), dtype=mindspore.uint8)
    net = TensorPrint()
    net(tensor)

if __name__ == "__main__":
    exec_print()
