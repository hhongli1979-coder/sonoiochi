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

"""contibution_ops"""
from ..._checkparam import Validator as validator
from ..primitive import  prim_attr_register, Primitive


class CombinedNonMaxSuppression(Primitive):
    r"""
    Greedily selects a subset of bounding boxes in descending order of score.

    .. warning::
        When input "max_output_size" is negative, it will be treated as 0.

    Note:
        This algorithm is agnostic to where the origin is in the coordinate system.
        This algorithm is invariant to orthogonal transformations and translations of the coordinate system;
        The output of this operation is the final boxes,
        scores and classes tensor returned after performing non_max_suppression.

    Inputs:
        - **boxes** (Tensor) - A Tensor of type float32 and shape (batch_size, num_boxes, x, 4).
         If x is 1, otherwise the same box shall be used for all classes,
         if x is equal to the number of classes, class-specific cells shall be used.

        - **scores** (Tensor) - A Tensor of type float32 and shape (batch_size, num_boxes, num_classes)
          representing a single score corresponding to each box (each row of boxes).

        - **max_output_size_per_class** (Tensor) - A 0-D Tensor of type int32, indicates the maximum number of boxes
          by non max suppression per class.

        - **max_total_size** (Tensor) - A 0-D Tensor of type int32 indicates the maximum number of boxes
          retained over all classes.

        - **iou_threshold**  (Tensor) - A 0-D float32 tensor representing the threshold for deciding
          whether boxes overlap too much with respect to IOU.

        - **score_threshold** (Tensor) - A 0-D float32 tensor representing the threshold for deciding when to remove
          boxes.

    Outputs:
        - **nmsed_boxes** - A Tensor of float32 with shape of (batch_size, num_detection, 4). Where num_detection is
          equal to max_total_size if pad_per_class is false, otherwise it is equal to the minimum of max_total_size
          and the product of max_output_size_per_class and num_class. It contains the non-max suppressed boxes.
        - **nmsed_scores** - A Tensor of float32 with shape of (batch_size, num_detection), which contains
          the classes for the boxes.
        - **nmsed_classes** - A Tensor of float32 with shape of (batch_size, num_detection), which contains
          the scores for the boxes.
        - **valid_detections** - A Tensor of int32 (batch_size,), which indicates
          the number of valid detections per batch item.

    Raises:
        TypeError: If the dtype of `boxes` `scores` `iou_threshold` `score threshold` are not float32.
        TypeError: If the dtype of `max_output_size_per_class` and `max_total_size` are not int32.
        ValueError: If `boxes` is not 4D.
        ValueError: If `max_output_size_per_class`, `max_total_size`, `iou_threshold` and `score threshold` are not 0D.
        ValueError: If shape[0] of `boxes` is not same with the shape[0] of `scores`.
        ValueError: If `scores` is not 3D.
        ValueError: If shape[1] of `boxes` is not same with the shape[1] of `scores`.
        ValueError: If shape[2] of `boxes` is not same with the shape[2] of `scores` or 1.
        ValueError: If shape[3] of `boxes` is not equal to 4.
        ValueError: If `max_total_size` < 0.
        ValueError: If `iou_threshold` not in [0, 1].

    Supported Platforms:
        ``Ascend````CPU``

    Examples:
        >>> boxes = Tensor(np.array([[[[200, 100, 150, 100]], \
                                      [[220, 120, 150, 100]], \
                                      [[190, 110, 150, 100]], \
                                      [[210, 112, 150, 100]]]])).astype('float32')
        >>> scores = Tensor(np.array([[[0.2000, 0.7000, 0.1000],[0.1000, 0.8000, 0.1000],[0.3000, 0.6000, 0.1000], \
                                       [0.0500, 0.9000, 0.0500]]])).astype('float32')
        >>> max_output_size_per_class = Tensor(4, mstype.int32)
        >>> max_total_size = Tensor(1, mstype.int32)
        >>> iou_threshold = Tensor(0.2, mstype.float32)
        >>> score_threshold = Tensor(0.2, mstype.float32)
        >>> net = P.CombinedNonMaxSuppression()
        >>> out = net(boxes, scores, max_output_size_per_class, max_total_size, iou_threshold, score_threshold)
        >>> print(out)
        [[[1., 1., 1., 1.]]], [[0.9]], [[1.]], [1]
    """

    @prim_attr_register
    def __init__(self, pad_per_class=False, clip_boxes=True):
        """Initialize CombinedNonMaxSuppression"""
        self.add_prim_attr("cust_aicpu", self.name)
        self.add_prim_attr("max_length", 10000)
        self.pad_per_class = validator.check_value_type("pad_per_class", pad_per_class, [bool], self.name)
        self.add_prim_attr('pad_per_class', self.pad_per_class)
        self.clip_boxes = validator.check_value_type("clip_boxes", clip_boxes, [bool], self.name)
        self.add_prim_attr('clip_boxes', self.clip_boxes)
