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
import numpy as np

import mindspore as ms
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops.operations.math_ops import Lu


class LuNet(nn.Cell):
    def __init__(self, output_idx_type=ms.int32):
        super(LuNet, self).__init__()
        self.lu = Lu(output_idx_type=output_idx_type)

    def construct(self, a):
        return self.lu(a)


def test_lu_dtype_float32():
    x_np = np.array([[[1.0,1.0],[1.0,1.0]],[[1.0,2.0],[3.0,4.0]]])
    input_x = Tensor(x_np.astype(np.float32))
    expect = Tensor([[[1.0000, 1.0000], [1.0000, 0.0000]], [[3.0000, 4.0000],[0.3333, 0.6667]]], ms.float32)
    _ = Tensor([[1, 2],[2, 2]], ms.float32)
    net = LuNet(ms.int32)
    lu, _ = net(input_x)
    rtol = 1.e-4
    atol = 1.e-4
    assert np.allclose(expect, lu.asnumpy(), rtol=rtol, atol=atol)



  
   



  
   
