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
import numpy as np
import mindspore.common.dtype as mstype
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.common.parameter import Parameter

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")

def test_net():
    x1 = Tensor(np.array([[1,2],[3,0],[1,2]]), mstype.int64)
    x2_indices = Tensor(np.array([[0,1],[0,2],[1,2]]), mstype.int64)
    x2_values = Tensor(np.array([5,1,7]), mstype.int64)
    x2_shape = Tensor(np.array([3,3]), mstype.int64)
    set_op = P.DenseToSparseSetOperation(set_operation='union',validate_indices=True)
    output = set_op(x1, x2_indices, x2_values, x2_shape)
    print(output)

