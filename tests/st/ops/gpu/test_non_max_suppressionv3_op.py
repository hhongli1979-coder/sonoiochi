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

def runMSRun(op, boxes, scores, max_output_size, iou_threshold, score_threshold):
    boxes = boxes
    scores = scores
    max_output_size = max_output_size
    score_threshold = score_threshold
    iou_threshold = iou_threshold

    sel_idx = op(boxes, scores, max_output_size, iou_threshold, score_threshold)
    sel_idx = sel_idx.asnumpy()
    return sel_idx

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_boxes_float16_scores_float16():
    """
    Feature: test NonMaxSuppressionV3
    Description: test cases for NonMaxSuppressionV3
    Expectation: the result match to numpy
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    nms_op2 = P.NonMaxSuppressionV3()
    boxes = Tensor(np.array([[70, 70, 45, 75], [30, 33, 43, 29]]), mindspore.float16)
    scores = Tensor(np.array([0.6, 0.1]), mindspore.float16)
    max_output_size = Tensor(5, mindspore.int32)
    score_threshold = Tensor(0.05, mindspore.float32)
    iou_threshold = Tensor(0.7, mindspore.float32)
    expected_idx = np.array([0, 1])
    sel_idx = runMSRun(nms_op2, boxes, scores, max_output_size, iou_threshold, score_threshold)
    np.testing.assert_almost_equal(sel_idx, expected_idx)
