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
    # print(boxes.shape)
    scores = scores
    # print(scores.shape)
    max_output_size = max_output_size
    # print(max_output_size.shape)
    score_threshold = score_threshold
    # print(score_threshold.shape)
    iou_threshold = iou_threshold
    # print(iou_threshold.shape)
    sel_idx = op(boxes, scores, max_output_size, iou_threshold, score_threshold)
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
    score_threshold = Tensor(0, mindspore.float32)
    iou_threshold  = Tensor(0.5, mindspore.float32)
    expected_idx = np.array([3, 2, 0])

    sel_idx = runMSRun(nms_op1, boxes, scores, max_output_size, iou_threshold, score_threshold)
    np.testing.assert_almost_equal(sel_idx, expected_idx)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_boxes_float16_scores_float16():
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    # CASE 3 - x2/x1 and y2/y1 sequence out of place
    nms_op4 = P.NonMaxSuppressionV3()
    boxes = Tensor(np.array([[70, 70, 45, 75], [30, 33, 43, 29]]), mindspore.float16)
    scores = Tensor(np.array([0.6, 0.1]), mindspore.float16)
    max_output_size = Tensor(5, mindspore.int32)
    score_threshold = Tensor(0.05, mindspore.float32)
    iou_threshold = Tensor(0.7, mindspore.float32)

    expected_idx = np.array([0, 1])

    sel_idx = runMSRun(nms_op4, boxes, scores, max_output_size, iou_threshold, score_threshold)
    np.testing.assert_almost_equal(sel_idx, expected_idx)

# @pytest.mark.level0
# @pytest.mark.platform_x86_gpu_training
# @pytest.mark.env_onecard
# def test_boxes_float32_scores_float64():
#     context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
#     # CASE 3 - x2/x1 and y2/y1 sequence out of place
#     nms_op5 = P.NonMaxSuppressionV3()
#     boxes = Tensor(np.array([[70, 70, 45, 75], [30, 33, 43, 29]]), mindspore.float32)
#     scores = Tensor(np.array([0.6, 0.1]), mindspore.float64)
#     max_output_size = Tensor(5, mindspore.int32)
#     score_threshold = Tensor(0.05, mindspore.float32)
#     iou_threshold = Tensor(0.7, mindspore.float32)

#     expected_idx = np.array([0, 1])

#     sel_idx = runMSRun(nms_op5, boxes, scores, max_output_size, iou_threshold, score_threshold)
#     np.testing.assert_almost_equal(sel_idx, expected_idx)

# @pytest.mark.level0
# @pytest.mark.platform_x86_gpu_training
# @pytest.mark.env_onecard
# def test_boxes_float64_scores_float32():
#     context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
#     # CASE 3 - x2/x1 and y2/y1 sequence out of place
#     nms_op6 = P.NonMaxSuppressionV3()

#     boxes = Tensor(np.array([[70, 70, 45, 75], [30, 33, 43, 29]]), mindspore.float64)
#     scores = Tensor(np.array([0.6, 0.1]), mindspore.float32)
#     max_output_size = Tensor(5, mindspore.int32)
#     score_threshold = Tensor(0.05, mindspore.float32)
#     iou_threshold = Tensor(0.7, mindspore.float32)

#     expected_idx = np.array([0, 1])

#     sel_idx = runMSRun(nms_op6, boxes, scores, max_output_size, iou_threshold, score_threshold)
#     np.testing.assert_almost_equal(sel_idx, expected_idx)

# @pytest.mark.level0
# @pytest.mark.platform_x86_gpu_training
# @pytest.mark.env_onecard
# def test_max_output_size_float():
#     context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
#     # CASE 3 - x2/x1 and y2/y1 sequence out of place
#     nms_op7 = P.NonMaxSuppressionV3()
#     boxes = Tensor(np.array([[70, 70, 45, 75], [30, 33, 43, 29]]), mindspore.float32)
#     scores = Tensor(np.array([0.6, 0.1]), mindspore.float32)
#     max_output_size = Tensor(5, mindspore.float32)
#     score_threshold = Tensor(0.05, mindspore.float32)
#     iou_threshold = Tensor(0.7, mindspore.float32)

#     expected_idx = np.array([0, 1])

#     sel_idx = runMSRun(nms_op7, boxes, scores, max_output_size, iou_threshold, score_threshold)
#     np.testing.assert_almost_equal(sel_idx, expected_idx)

# def test_0D():
#     context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
#     nms_op6 = P.NonMaxSuppressionV3()
#     boxes = Tensor(np.array(1), mindspore.float32)
#     scores = Tensor(np.array(1), mindspore.float32)
#     max_output_size = Tensor(5, mindspore.int32)
#     iou_threshold = Tensor(0.5, mindspore.float32)
#     score_threshold = Tensor(0, mindspore.float32)

#     sel_idx = runMSRun(nms_op6, boxes, scores, max_output_size, iou_threshold, score_threshold) 

# @pytest.mark.level0
# @pytest.mark.platform_x86_gpu_training
# @pytest.mark.env_onecard
# def test_max_output_size_negative():
#     context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
#     # CASE 3 - x2/x1 and y2/y1 sequence out of place
#     nms_op11 = P.NonMaxSuppressionV3()
#     boxes = Tensor(np.array([[70, 70, 45, 75], [30, 33, 43, 29]]), mindspore.float32)
#     scores = Tensor(np.array([0.6, 0.1]), mindspore.float32)
#     max_output_size = Tensor(-1, mindspore.int32)
#     score_threshold = Tensor(0.05, mindspore.float32)
#     iou_threshold = Tensor(0.7, mindspore.float32)

#     expected_idx = np.array([0, 1])

#     sel_idx = runMSRun(nms_op11, boxes, scores, max_output_size, iou_threshold, score_threshold)
#     np.testing.assert_almost_equal(sel_idx, expected_idx)

# @pytest.mark.level0
# @pytest.mark.platform_x86_gpu_training
# @pytest.mark.env_onecard
# def test_iou_threshold_above_one():
#     context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
#     # CASE 3 - x2/x1 and y2/y1 sequence out of place
#     nms_op13 = P.NonMaxSuppressionV3()
#     boxes = Tensor(np.array([[70, 70, 45, 75], [30, 33, 43, 29]]), mindspore.float32)
#     scores = Tensor(np.array([0.6, 0.1]), mindspore.float32)
#     max_output_size = Tensor(2, mindspore.int32)
#     score_threshold = Tensor(0.05, mindspore.float32)
#     iou_threshold = Tensor(1.2, mindspore.float32)

#     expected_idx = np.array([0, 1])

#     sel_idx = runMSRun(nms_op13, boxes, scores, max_output_size, iou_threshold, score_threshold)
#     np.testing.assert_almost_equal(sel_idx, expected_idx)
