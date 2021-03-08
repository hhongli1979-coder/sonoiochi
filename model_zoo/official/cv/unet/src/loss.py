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

import mindspore
import mindspore.nn as nn
import mindspore.ops.operations as F
from mindspore.nn.loss.loss import _Loss


class DiceLoss(_Loss):
    def __init__(self, eps=1e-5):
        super(DiceLoss, self).__init__()
        self.reduce_sum = F.ReduceSum()
        self.reduce_mean = F.ReduceMean()
        self.eps = eps
        self.flatten = F.Flatten()
        self.softmax = F.Softmax(axis=-1)

    def construct(self, logits, label):
        logits = self.flatten(self.softmax(logits))
        label = self.flatten(label)
        inter = self.reduce_sum(logits * label, 1)
        union = self.reduce_sum(logits, 1) + self.reduce_sum(label, 1) + self.eps
        dice_coeff = (2 * inter + self.eps) / union
        loss = 1 - self.reduce_mean(dice_coeff)
        return self.get_loss(loss)


class CrossEntropyWithLogits(_Loss):
    def __init__(self):
        super(CrossEntropyWithLogits, self).__init__()
        self.transpose_fn = F.Transpose()
        self.reshape_fn = F.Reshape()
        self.softmax_cross_entropy_loss = nn.SoftmaxCrossEntropyWithLogits()
        self.cast = F.Cast()
        self.dice_loss = DiceLoss()

    def construct(self, logits, label):
        # NCHW->NHWC
        logits = self.transpose_fn(logits, (0, 2, 3, 1))
        logits = self.cast(logits, mindspore.float32)
        label = self.transpose_fn(label, (0, 2, 3, 1))

        loss = self.reduce_mean(
            self.softmax_cross_entropy_loss(self.reshape_fn(logits, (-1, 2)), self.reshape_fn(label, (-1, 2))))
        dice_loss = self.dice_loss(logits, label)
        return self.get_loss(loss + dice_loss)


class MultiCrossEntropyWithLogits(nn.Cell):
    def __init__(self):
        super(MultiCrossEntropyWithLogits, self).__init__()
        self.loss = CrossEntropyWithLogits()
        self.squeeze = F.Squeeze()

    def construct(self, logits, label):
        total_loss = 0
        for i in range(len(logits)):
            total_loss += self.loss(self.squeeze(logits[i:i + 1]), label)
        return total_loss
