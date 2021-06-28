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
decode utils
"""
>>>>>>> fcdb695dcc... fix
import mindspore.nn as nn
from mindspore import dtype as mstype
import mindspore.ops as ops
from src.models.utils import _gather_feat, _tranpose_and_gather_feat


def _nms(heat, kernel=3):
    cast = ops.Cast()
    select = ops.Select()
    zeroslike = ops.ZerosLike()
    equal = ops.Equal()
    # pad = (kernel - 1) // 2
    pool = nn.MaxPool2d((kernel, kernel), stride=1, pad_mode='same')
    heat = cast(heat, mstype.float16)
    hmax = pool(heat)
    keep = equal(hmax, heat)
    input_x = zeroslike(heat)
    M = select(keep, heat, input_x)
    M = cast(M, mstype.float32)
    return M


def _topk(scores, K=40):
    batch, cat, height, width = scores.shape
    topk = ops.TopK(sorted=True)
    cast = ops.Cast()
    topk_scores, topk_inds = topk(scores.view(batch, cat, -1), K)
    topk_inds = topk_inds % (height * width)
    div = ops.Div()
    topk_ys = cast(div(topk_inds, width), mstype.float32)
    topk_xs = cast((topk_inds % width), mstype.float32)
    topk_score, topk_ind = topk(topk_scores.view(batch, -1), K)
    topk_clses = cast(div(topk_ind, K), mstype.int32)
    topk_inds = _gather_feat(
        topk_inds.view(batch, -1, 1), topk_ind).view(batch, K)
    topk_ys = _gather_feat(topk_ys.view(batch, -1, 1), topk_ind).view(batch, K)
    topk_xs = _gather_feat(topk_xs.view(batch, -1, 1), topk_ind).view(batch, K)
    return topk_score, topk_inds, topk_clses, topk_ys, topk_xs


def mot_decode(heat, wh, reg=None, ltrb=False, K=100):
    cast = ops.Cast()
    concat = ops.Concat(axis=2)
<<<<<<< HEAD
    batch,_ = heat.shape
=======
    batch, _ = heat.shape
>>>>>>> fcdb695dcc... fix
    heat = _nms(heat)
    scores, inds, clses, ys, xs = _topk(heat, K=K)
    if reg is not None:
        reg = _tranpose_and_gather_feat(reg, inds)
        reg = reg.view(batch, K, 2)
        xs = xs.view(batch, K, 1) + reg[:, :, 0:1]
        ys = ys.view(batch, K, 1) + reg[:, :, 1:2]
    else:
        xs = xs.view(batch, K, 1) + 0.5
        ys = ys.view(batch, K, 1) + 0.5
    wh = _tranpose_and_gather_feat(wh, inds)
    if ltrb:
        wh = wh.view(batch, K, 4)
    else:
        wh = wh.view(batch, K, 2)
    clses = clses.view(batch, K, 1)
    clses = cast(clses, mstype.float32)
    scores = scores.view(batch, K, 1)
    if ltrb:
        bboxes = concat((xs - wh[..., 0:1],
                         ys - wh[..., 1:2],
                         xs + wh[..., 2:3],
                         ys + wh[..., 3:4]))
    else:
        bboxes = concat((xs - wh[..., 0:1] / 2,
                         ys - wh[..., 1:2] / 2,
                         xs + wh[..., 0:1] / 2,
                         ys + wh[..., 1:2] / 2))
    detections = concat((bboxes, scores, clses))
    return detections, inds
