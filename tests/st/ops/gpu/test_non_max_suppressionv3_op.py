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
import pytest

import mindspore.context as context
import mindspore
from mindspore import Tensor
from mindspore.ops import operations as P

def runMSRun(op, boxes, scores, max_output_size, iou_threshold, scores_threshold):
    boxes = boxes
    # print(boxes.shape)
    scores = scores
    # print(scores.shape)
    max_output_size = max_output_size
    # print(max_output_size.shape)
    scores_threshold = scores_threshold
    # print(scores_threshold.shape)
    iou_threshold = iou_threshold
    # print(iou_threshold.shape)
    sel_idx = op(boxes, scores, max_output_size, iou_threshold, scores_threshold)
    sel_idx = sel_idx.asnumpy()
    return sel_idx

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_non_max_suppression_case_1():
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    # CASE 1  - FULL OVERLAP BOXES - Every box is duplicated and has a different score
    nms_op1 = P.NonMaxSuppressionV3()
    boxes = Tensor(np.array([[1, 2, 3, 4], [1, 3, 3, 4], [1, 3, 4, 4], [1, 1, 4, 4], [1, 1, 3, 4]]), mindspore.float32)
    scores = Tensor(np.array([0.4, 0.5, 0.72, 0.9, 0.45]), mindspore.float32)
    max_output_size  = Tensor(5, mindspore.int32)
    scores_threshold = Tensor(0, mindspore.float32)
    iou_threshold  = Tensor(0.5, mindspore.float32)
    expected_idx = np.array([3, 2, 0])

    sel_idx = runMSRun(nms_op1, boxes, scores, max_output_size, iou_threshold, scores_threshold)
    np.testing.assert_almost_equal(sel_idx, expected_idx)