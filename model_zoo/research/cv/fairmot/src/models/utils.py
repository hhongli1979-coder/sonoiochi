<<<<<<< HEAD
=======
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
"""
utils
"""
>>>>>>> fcdb695dcc... fix
import mindspore.ops as ops


def _gather_feat(feat, ind):
    dim = feat.shape[2]
    expand_dims = ops.ExpandDims()
    ind = expand_dims(ind, 2)
    shape = (ind.shape[0], ind.shape[1], dim)
    broadcast_to = ops.BroadcastTo(shape)
    ind = broadcast_to(ind)
    feat = ops.GatherD()(feat, 1, ind)
    return feat


def _tranpose_and_gather_feat(feat, ind):
    transpose = ops.Transpose()
    feat = transpose(feat, (0, 2, 3, 1))
    feat = feat.view(feat.shape[0], -1, feat.shape[3])
    feat = _gather_feat(feat, ind)
    return feat
