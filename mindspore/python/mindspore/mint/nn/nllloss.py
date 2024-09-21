# Copyright 2024 Huawei Technologies Co., Ltd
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
"""mint nn functional."""
from __future__ import absolute_import
import mindspore.ops as ops
from mindspore.ops.auto_generate import nllloss_2d_op, masked_fill_op, masked_select
from mindspore.ops.auto_generate.pyboost_inner_prim import nllloss_impl
from mindspore.ops.function.nn_func import log_softmax_ext as log_softmax
from mindspore.ops.functional import eq
from mindspore.ops.auto_generate import flatten_ext as flatten
from mindspore.ops.function.array_func import gather_ext as gather

def _nllloss_nd(input, target, weight=None, ingore_index=-100, reduction='mean'):
    input_dim = input.ndim
    if input_dim < 1:
        raise ValueError(f"input dim should be less than 1, but got {input_dim}")
    if input_dim != 1 and input.shape[0] != target.shape[0]:
        raise ValueError(f"input bacth_size should be equal to target batch_size, but got {input.shape[0]} and {target.shape[0]}")
    if input_dim == 1 or input_dim == 2:
        return nllloss_impl(input, target, weight, reduction, ingore_index)
    if input_dim == 4:
        return nllloss_2d_op(input, target, weight, reduction, ingore_index)
    # input_dim==3 or input_dim>4
    n = target.shape[0]
    c = target.shape[1]
    out_size = (n,) + target.shape[2:]
    if input.size > 0:
        input = input.view((n, c, 1, -1))
    else:
        input = input.view((n, c, 0, 0))
    if target.size > 0:
        target = target.view((n, 1, -1))
    else:
        target = target.view((n, 0, 0))
    if reduction != 'none':
        return nllloss_2d_op(input, target, weight, reduction, ingore_index)
    ret = nllloss_2d_op(input, target, weight, reduction, ingore_index)
    return ret.view(out_size)

def cross_entropy(input, target, weight=None, ingore_index=-100, reduction='mean', label_smoothing=0.0):
    class_dim = 0 if input.ndim == 1 else 1
    n_classes = input.shape[class_dim]
    input = log_softmax(input, class_dim, dtype=input.dtype)
    # for probabilities
    if input.shape == target.shape:
        if label_smoothing > 0.0:
            target = target * (1 - label_smoothing) + label_smoothing / n_classes
        loss = input * target
        if weight != None:
            # weight shape (c) -> (1, c, 1,...,1) or (c)
            weight_shape = tuple([1 for _ in range(input.ndim)])
            weight_shape[class_dim] = n_classes
            weight_ = weight.view(weight_shape)
            loss = loss * weight_
        if reduction == "mean":
            return -loss.sum() / (input.size / n_classes)
        if reduction == "sum":
            return -loss.sum()
        if reduction == "none":
            return -loss.sum(class_dim)
        raise ValueError(f"redution value {reduction} not valid.")
    # for class indices
    nllloss =  _nllloss_nd(input, target, weight, ingore_index, reduction)
    if label_smoothing > 0.0:
        if weight != None:
            weight_shape = tuple([1 for _ in range(input.ndim)])
            weight_shape[class_dim] = n_classes
            weight_ = weight.view(weight_shape)
            smooth_loss = -(input * weight_).sum(class_dim)
        else:
            smooth_loss = -input.sum(class_dim)
        ignore_mask = eq(target, ingore_index)
        smooth_loss = masked_fill_op(smooth_loss, ignore_mask, ops.cast(0, loss.dtype))
        if reduction == "mean":
            if  weight!=None:
                ret =  smooth_loss.sum() / gather(weight, 0, flatten(masked_select(target, ~ignore_mask))).sum()
            else:
                smooth_loss = masked_select(smooth_loss, ~ignore_mask)
                ret = smooth_loss.mean();
        elif reduction == "sum":
            ret = smooth_loss.sum()
        elif reduction == "none":
            ret = smooth_loss
        else:
            raise ValueError(f"redution value {reduction} not valid.")
        return (1 - label_smoothing) * nllloss + ret * (label_smoothing / n_classes)

    return nllloss

