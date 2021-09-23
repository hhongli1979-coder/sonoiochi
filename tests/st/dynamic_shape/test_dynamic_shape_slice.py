#  Copyright 2021 Huawei Technologies Co., Ltd
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#  http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
from mindspore.c_expression import Tensor as Tensor_

import mindspore.common.dtype as mstype
import mindspore.context as context
import mindspore.nn as nn
import numpy as np
from mindspore import Tensor
from mindspore.ops import operations as P

context.set_context(mode=context.GRAPH_MODE)
class NetIndex(nn.Cell):
    def __init__(self):
        super(NetIndex, self).__init__()
        self.unique = P.Unique()

    def construct(self, g_dyn_tensor, g_dyn_index, common_tensor, common_tensor_index, scalar):
        dyn_tensor = self.unique(g_dyn_tensor)
        dyn_index = self.unique(g_dyn_index)

        dyn_dyn_result = dyn_tensor[dyn_index]
        dyn_scalar_result = dyn_tensor[scalar]
        dyn_tensor_result = dyn_tensor[common_tensor_index]

        common_dyn_result = common_tensor[dyn_index]
        common_scalar_result = common_tensor[scalar]
        common_tensor_result = common_tensor[common_tensor_index]
        return dyn_dyn_result, dyn_scalar_result, dyn_tensor_result, \
               common_dyn_result, common_scalar_result, common_tensor_result


class NetSlice(nn.Cell):
    def __init__(self):
        super(NetSlice, self).__init__()
        self.unique = P.Unique()

    def construct(self, g_dyn_tensor, common_tensor1d, common_tensor4d, g_dyn_index, common_tensor_index, scalar):
        dyn_tensor = self.unique(g_dyn_tensor)
        dyn_index = self.unique(g_dyn_index)

        dyn_dyn_result = dyn_tensor[:dyn_index]
        dyn_scalar_result = dyn_tensor[:scalar]
        dyn_tensor_result = dyn_tensor[:common_tensor_index]

        common_dyn_result = common_tensor1d[:dyn_index]
        common_scalar_result = common_tensor1d[:scalar]
        common_tensor_result = common_tensor1d[:common_tensor_index]

        common_tensor4d_dyn_index_result = common_tensor4d[:, :dyn_index, :, :]
        common_tensor4d_scalar_index_result = common_tensor4d[:, :, :scalar, :, :]
        common_tensor4d_tensor_index_reslut = common_tensor4d[:, :, :common_tensor_index, :, :]
        return dyn_dyn_result, dyn_scalar_result, dyn_tensor_result, \
               common_dyn_result, common_scalar_result, common_tensor_result, \
               common_tensor4d_dyn_index_result, common_tensor4d_scalar_index_result, common_tensor4d_tensor_index_reslut


# test dynamic_tensor[scalar] and dynamic_tensor[common_tensor]
def test_unqiue_slice():
    unique_tensor = Tensor(np.array([1, 1, 2, 2, 3, 3]), mstype.int32)
    tensor_index = Tensor([1], mstype.int32)
    unique_index = Tensor([np.array([1, 1, 1, 1, 1, 1])], mstype.int32)
    common_tensor = Tensor(np.array([1, 2, 3]), mstype.int32)
    common_tensor_4d = Tensor(np.arange(0, 4 * 4 * 4 * 4).reshape(4, 4, 4, 4))

    slice_net = NetSlice()
    dyn_dyn_result, dyn_scalar_result, dyn_tensor_result, \
    common_dyn_result, common_scalar_result, common_tensor_result, \
    common_tensor4d_dyn_index_result, common_tensor4d_scalar_index_result, common_tensor4d_tensor_index_reslut \
        = slice_net(unique_tensor, common_tensor, common_tensor_4d, unique_index, tensor_index, 1)
    print("dyn_dyn_result : {}".format(dyn_dyn_result.asnumpy()))
    print("dyn_scalar_result : {}".format(dyn_scalar_result.asnumpy()))
    print("dyn_tensor_result : {}".format(dyn_tensor_result.asnumpy()))

    print("common_dyn_result : {}".format(common_dyn_result.asnumpy()))
    print("common_scalar_result : {}".format(common_scalar_result.asnumpy()))
    print("common_tensor_result : {}".format(common_tensor_result.asnumpy()))

    print("common4d_dyn_result : {}".format(common_tensor4d_dyn_index_result.asnumpy()))
    print("common4d_scalar_result : {}".format(common_tensor4d_scalar_index_result.asnumpy()))
    print("common4d_tensor_result : {}".format(common_tensor4d_tensor_index_reslut.asnumpy()))
    assert (np.all(dyn_dyn_result.asnumpy() == common_scalar_result.asnumpy()))
    assert (np.all(dyn_scalar_result.asnumpy() == common_scalar_result.asnumpy()))
    assert (np.all(dyn_tensor_result.asnumpy() == common_scalar_result.asnumpy()))

    assert (np.all(common_dyn_result.asnumpy() == common_scalar_result.asnumpy()))
    assert (np.all(common_tensor_result.asnumpy() == common_scalar_result.asnumpy()))

    assert (np.all(common_tensor4d_dyn_index_result.asnumpy() == common_tensor4d_scalar_index_result.asnumpy()))
    assert (np.all(common_tensor4d_scalar_index_result.asnumpy() == common_tensor4d_tensor_index_reslut.asnumpy()))

def test_tensor_index():
    unique_tensor = Tensor(np.array([1, 1, 2, 2, 3, 3]), mstype.int32)
    tensor_index = Tensor([1], mstype.int32)
    unique_index = Tensor([np.array([1, 1, 1, 1, 1, 1])], mstype.int32)
    common_tensor = Tensor(np.array([1, 2, 3]), mstype.int32)

    index_net = NetIndex()
    dyn_dyn_result, dyn_scalar_result, dyn_tensor_result, \
    common_dyn_result, common_scalar_result, common_tensor_result, \
        = index_net(unique_tensor, common_tensor, unique_index, tensor_index, 1)
    print("dyn_dyn_result : {}".format(dyn_dyn_result.asnumpy()))
    print("dyn_scalar_result : {}".format(dyn_scalar_result.asnumpy()))
    print("dyn_tensor_result : {}".format(dyn_tensor_result.asnumpy()))

    print("common_dyn_result : {}".format(common_dyn_result.asnumpy()))
    print("common_scalar_result : {}".format(common_scalar_result.asnumpy()))
    print("common_tensor_result : {}".format(common_tensor_result.asnumpy()))
    assert (np.all(dyn_dyn_result.asnumpy() == common_scalar_result.asnumpy()))
    assert (np.all(dyn_scalar_result.asnumpy() == common_scalar_result.asnumpy()))
    assert (np.all(dyn_tensor_result.asnumpy() == common_scalar_result.asnumpy()))

    assert (np.all(common_dyn_result.asnumpy() == common_scalar_result.asnumpy()))
    assert (np.all(common_tensor_result.asnumpy() == common_scalar_result.asnumpy()))

