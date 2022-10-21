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
"""test sparsify"""
import numpy as np
import scipy

from mindspore import Tensor, CSRTensor, COOTensor, context, ops
from mindspore import dtype as mstype
from mindspore.nn import Cell
from mindspore.rewrite import sparsify, ArgType


class TestNet(Cell):
    def __init__(self):
        super().__init__()

    def construct(self, x, y, z):
        a = ops.square(ops.sin(x))
        b = ops.reduce_sum(a, 1)
        c = ops.mul(ops.sqrt(y), z)
        d = ops.reduce_sum(c + z, 1)
        return b + d


def np_test_net(x, y, z):
    a = scipy.sparse.csr_matrix((np.square(np.sin(x.data)), x.indices, x.indptr), x.shape)
    b = a.sum(1).reshape(-1, 1)
    c = (y.sqrt()).multiply(z).data
    d = (c + z).sum(1).reshape(-1)
    return b + d


def test_cell():
    func = TestNet()
    sparse_test = sparsify(func, (ArgType.CSR, ArgType.CSR, ArgType.DENSE))
    x = CSRTensor(
        Tensor([0, 1, 3, 3], mstype.int32), Tensor([2, 0, 1], mstype.int32), Tensor([4, 5, 6], mstype.float32), (3, 4))
    y = CSRTensor(
        Tensor([0, 0, 1, 2], mstype.int32), Tensor([1, 1], mstype.int32), Tensor([2, 3], mstype.float32), (3, 2))
    z = Tensor([[0, 1], [2, 3], [4, 5]], mstype.float32)
    output = sparse_test(x, y, z)

    x_np = scipy.sparse.csr_matrix((x.values.asnumpy(), x.indices.asnumpy(), x.indptr.asnumpy()), x.shape)
    y_np = scipy.sparse.csr_matrix((y.values.asnumpy(), y.indices.asnumpy(), y.indptr.asnumpy()), y.shape)
    z_np = np.array(z.asnumpy())
    expect = np_test_net(x_np, y_np, z_np)
    assert np.allclose(output.asnumpy(), expect)
