# Copyright 2021 Huawei Technologies Co., Ltd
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

import mindspore.ops as ops
import mindspore.nn as nn
from mindspore import Tensor
import mindspore as ms
from mindspore.nn.loss.loss import _Loss
import numpy as np

class PrototypicalLoss(_Loss):
    '''
    Loss class deriving from Module for the prototypical loss function defined below
    '''
    def __init__(self, n_support):
        super(PrototypicalLoss, self).__init__()
        self.n_support = n_support
        self.eq = ops.Equal()
        self.sum = ops.ReduceSum(keep_dims=True)
        self.log_softmax = nn.LogSoftmax(1)
        self.gather = ops.GatherD()
        self.squeeze = ops.Squeeze()
        self.max = ops.Argmax(2)
        self.cast = ops.Cast()
        self.stack = ops.Stack()
        self.reshape = ops.Reshape()

    def construct(self, inp, target):
        classes, _ = ops.Unique()(target)
        n_classes = len(classes)
        q0 = self.eq(target, classes[0])
        q1 = countbool(q0)
        q2 = self.cast(q1, ms.float32)
        q3 = self.cast(sum(q2), ms.int32)
        n_query = int((q3 - Tensor(self.n_support, ms.int32)).asnumpy())  # 特别慢
        support_idxs = []
        # support_idxs = list(map(supp_idxs, classes))
        for class_c in classes:
            support_idx = self.supp_idxs(target, class_c)
            support_idxs.append(support_idx)
        # prototypes = self.stack([inp[idx_list].mean(0) for idx_list in support_idxs])
        prototypes = []
        for idx_list in support_idxs:
            prototypes.append(inp[idx_list].mean(0))
        prototypes = self.stack(prototypes)
        # query_idxs = stack(list(map(lambda c: nonZero(eq(target, c))[n_support:], classes))).view(-1)
        query_idxs = []
        for c in classes:
            query_idx = nonZero(self.eq(target, c))[self.n_support:]
            query_idxs.append(query_idx)
        query_idxs = self.stack(query_idxs).view(-1)
        query_samples = inp[query_idxs]
        # print(query_samples, query_samples.s)
        # print(prototypes)
        dists = euclidean_dist(query_samples, prototypes)
        log_p_y = self.log_softmax(-dists)
        # log_p_y = unsqueeze(log_p_y, 2)
        log_p_y = self.reshape(log_p_y, (n_classes, n_query, -1))
        # print(log_p_y.dtype)
        # log_p_y = log_p_y.view((n_classes, n_query, -1))
        # log_p_y = cast(log_p_y, ms.int32)

        target_inds = Tensor(list(range(0, n_classes)), ms.int32)
        target_inds = target_inds.view(n_classes, 1, 1)
        target_inds = ops.BroadcastTo((n_classes, n_query, 1))(target_inds)  # to int64
        # print(target_inds.dtype)
        # x = gather(log_p_y, int(2), target_inds)
        loss_val = -self.squeeze(self.gather(log_p_y, int(2), target_inds)).view(-1).mean()
        return loss_val

    def supp_idxs(self, target, c):
        return self.squeeze(nonZero(self.eq(target, c))[:self.n_support])


def euclidean_dist(x, y):
    '''
    Compute euclidean distance between two tensors
    '''
    # x: N x D
    # y: M x D
    n = x.shape[0]
    m = y.shape[0]
    d = x.shape[1]

    expendDims = ops.ExpandDims()
    broadcastTo = ops.BroadcastTo((n, m, d))
    Pow = ops.Pow()
    reducesum = ops.ReduceSum()


    if d != y.shape[1]:
        raise Exception
    x = broadcastTo(expendDims(x, 1))
    y = broadcastTo(expendDims(y, 0))
    return reducesum(Pow(x-y, 2), 2)


def nonZero(inp):
    inp = inp.asnumpy()
    output = np.argwhere(inp)
    return Tensor(output, ms.int32)

def countbool(inp):
    l = len(inp)
    ones = ops.Ones()(l, ms.int32)
    zeros = ops.Zeros()(l, ms.int32)
    return ops.Select()(inp, ones, zeros)

def prototypical_loss_or_acc(inp, target, n_support):
    '''
    Inspired by https://github.com/jakesnell/prototypical-networks/blob/master/protonets/models/few_shot.py

    Compute the barycentres by averaging the features of n_support
    samples for each class in target, computes then the distances from each
    samples' features to each one of the barycentres, computes the
    log_probability for each n_query samples for each one of the current
    classes, of appartaining to a class c, loss and accuracy are then computed
    and returned
    Args:
    - input: the model output for a batch of samples
    - target: ground truth for the above batch of samples
    - n_support: number of samples to keep in account when computing
      barycentres, for each one of the current classes
    '''
    eq = ops.Equal()
    reducesum = ops.ReduceSum(keep_dims=True)
    log_softmax = nn.LogSoftmax(1)
    gather = ops.GatherD()
    squeeze = ops.Squeeze()
    argmax = ops.Argmax(2)
    cast = ops.Cast()
    stack = ops.Stack()
    reshape = ops.Reshape()
    # unsqueeze = ops.ExpandDims()
    def supp_idxs(c):
        return squeeze(nonZero(eq(target, c))[:n_support])

    classes, _ = ops.Unique()(target)
    n_classes = len(classes)
    q0 = eq(target, classes[0])
    q1 = countbool(q0)
    q2 = cast(q1, ms.float32)
    q3 = cast(reducesum(q2), ms.int32)
    n_query = int((q3 - Tensor(n_support, ms.int32)).asnumpy()[0])
    support_idxs = []
    # support_idxs = list(map(supp_idxs, classes))
    for class_c in classes:
        support_idx = supp_idxs(class_c)
        support_idxs.append(support_idx)
    # prototypes = stack([inp[idx_list].mean(0) for idx_list in support_idxs])
    prototypes = []
    for idx_list in support_idxs:
        prototypes.append(inp[idx_list].mean(0))
    prototypes = stack(prototypes)
    # query_idxs = stack(list(map(lambda c: nonZero(eq(target, c))[n_support:], classes))).view(-1)
    query_idxs = []
    for c in classes:
        query_idx = nonZero(eq(target, c))[n_support:]
        query_idxs.append(query_idx)
    query_idxs = stack(query_idxs).view(-1)
    query_samples = inp[query_idxs]
    # print(query_samples, query_samples.s)
    # print(prototypes)
    dists = euclidean_dist(query_samples, prototypes)
    log_p_y = log_softmax(-dists)
    # log_p_y = unsqueeze(log_p_y, 2)
    log_p_y = reshape(log_p_y, (n_classes, n_query, -1))
    # print(log_p_y.dtype)
    # log_p_y = log_p_y.view((n_classes, n_query, -1))
    # log_p_y = cast(log_p_y, ms.int32)

    target_inds = Tensor(list(range(0, n_classes)), ms.int32)
    target_inds = target_inds.view(n_classes, 1, 1)
    target_inds = ops.BroadcastTo((n_classes, n_query, 1))(target_inds)  #to int64
    # print(target_inds.dtype)
    # x = gather(log_p_y, int(2), target_inds)
    loss_val = -squeeze(gather(log_p_y, int(2), target_inds)).view(-1).mean()
    y_hat = argmax(log_p_y)
    acc_val = cast(eq(y_hat, squeeze(target_inds)), ms.float32).mean()
    # return loss_val
    return loss_val, acc_val
