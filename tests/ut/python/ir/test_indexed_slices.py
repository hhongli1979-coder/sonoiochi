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
"""
@File  : test_indexed_slices.py
@Author:
@Date  : 2019-06-04
@Desc  : test mindspore indexed_slices's operation
"""
import numpy as np
import pytest

import mindspore as ms
import mindspore.common.api as me
import mindspore.nn as nn
from mindspore.ops import composite as C
from mindspore.ops import functional as F
from mindspore.ops import operations as P
from mindspore import Tensor, IndexedSlices, context
from mindspore.common.initializer import initializer
from mindspore.common.parameter import Parameter


def test_indexed_slices_mul():
    context.set_context(mode=context.GRAPH_MODE, save_graphs=True)
    class IndexedSlicesMul(nn.Cell):
        def __init__(self):
            super(IndexedSlicesMul, self).__init__()
            self.dense_shape = (3, 4)
        def construct(self, indices, values):
            x = IndexedSlices(indices, values, self.dense_shape)
            return F.indexed_slices_mul(x, x)
    indices = Tensor([[0, 0], [1, 2]])
    values = Tensor([1, 2], dtype=ms.float32)
    IndexedSlicesMul()(indices, values)


def test_indexed_slices_make_indexed_slices():
    context.set_context(mode=context.GRAPH_MODE, save_graphs=True)
    class MakeIndexedSlices(nn.Cell):
        def __init__(self):
            super(MakeIndexedSlices, self).__init__()
            self.dense_shape = (3, 4)
        def construct(self, indices, values):
            return IndexedSlices(indices, values, self.dense_shape)
    indices = Tensor([[0, 0], [1, 2]])
    values = Tensor([1, 2], dtype=ms.float32)
    MakeIndexedSlices()(indices, values)


def test_indexed_slices_attr():
    class IndexedSlicesGetAttr(nn.Cell):
        context.set_context(mode=context.GRAPH_MODE, save_graphs=True)
        def __init__(self):
            super(IndexedSlicesGetAttr, self).__init__()
            self.dense_shape = (3, 4)
        def construct(self, indices, values):
            x = IndexedSlices(indices, values, self.dense_shape)
            return x.values(), x.indices(), x.dense_shape()
    indices = Tensor([[0, 0], [1, 2]])
    values = Tensor([1, 2], dtype=ms.float32)
    IndexedSlicesGetAttr()(indices, values)


def test_indexed_slices_zeros_like():
    class ZerosLike(nn.Cell):
        context.set_context(mode=context.GRAPH_MODE, save_graphs=True)
        def __init__(self):
            super(ZerosLike, self).__init__()
            self.dense_shape = (3, 4)
        def construct(self, indices, values):
            x = IndexedSlices(indices, values, self.dense_shape)
            return C.zeros_like(x)
    indices = Tensor([[0, 0], [1, 2]])
    values = Tensor([1, 2], dtype=ms.float32)
    ZerosLike()(indices, values)


def test_indexed_slices_sparse_gatherv2_grad_all():
    grad_all = C.GradOperation('get_all', get_all=True)
    class SparseGatherV2(nn.Cell):
        context.set_context(mode=context.GRAPH_MODE, save_graphs=True)
        def __init__(self):
            super(SparseGatherV2, self).__init__()
            self.sparse_gatherv2 = P.SparseGatherV2()
            self.axis = 0
        def construct(self, params, indices):
            return self.sparse_gatherv2(params, indices, self.axis)
    params = Tensor(np.ones([3, 1, 2]).astype(np.int32))
    indices = Tensor(np.array([0, 1]).astype(np.int32))
    grad_all(SparseGatherV2())(params, indices)


def test_indexed_slices_sparse_gatherv2_with_param_grad_all():
    grad_all = C.GradOperation('get_all', get_all=True)
    class SparseGatherV2(nn.Cell):
        context.set_context(mode=context.GRAPH_MODE, save_graphs=True)
        def __init__(self):
            super(SparseGatherV2, self).__init__()
            self.sparse_gatherv2 = P.SparseGatherV2()
            self.axis = 0
            self.params = Parameter(Tensor(np.ones([3, 1, 2]).astype(np.int32)), name="params")
        def construct(self, indices):
            return self.sparse_gatherv2(self.params, indices, self.axis)
    indices = Tensor(np.array([0, 1]).astype(np.int32))
    grad_all(SparseGatherV2())(indices)


def test_indexed_slices_env_get():
    pass
