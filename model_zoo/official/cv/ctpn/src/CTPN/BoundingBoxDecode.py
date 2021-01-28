import numpy as np
import mindspore.nn as nn
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore import Tensor
from mindspore import context
class BoundingBoxDecode(nn.Cell):
    """
       Proposal subnet.

       Args:
           config (dict): Config.
       Returns:
           Tensor, encoded bounding boxes.

       Examples:
           Proposal(config = config, batch_size = 1, num_classes = 81, use_sigmoid_cls = True, \
                    target_means=(.0, .0, .0, .0), target_stds=(1.0, 1.0, 1.0, 1.0))
       """

    def __init__(self):
        super(BoundingBoxDecode, self).__init__()
        self.split = P.Split(axis=1, output_num=4)
        self.ones = 1.0
        self.half = 0.5
        self.log = P.Log()
        self.exp = P.Exp()
        self.concat = P.Concat(axis=1)

    def construct(self, bboxes, deltas):
        """
        computes the distance from ground-truth boxes to the given boxes, normed by their size
        :param anchor_box: n * 4 numpy array, given boxes
        :param gt_box: n * 4 numpy array, ground-truth boxes
        :return: deltas: n * 4 numpy array, ground-truth boxes
        """
        x1, y1, x2, y2 = self.split(bboxes)
        width = x2 - x1 + self.ones
        height = y2 - y1 + self.ones
        ctr_x = x1 + self.half * width
        ctr_y = y1 + self.half * height

        dx, dy, dw, dh = self.split(deltas)

        pred_ctr_x = ctr_x
        pred_ctr_y = dy * height + ctr_y
        pred_w = width
        pred_h = self.exp(dh) * height

        x1 = pred_ctr_x - self.half * pred_w
        y1 = pred_ctr_y - self.half * pred_h
        x2 = pred_ctr_x + self.half * pred_w
        y2 = pred_ctr_y + self.half * pred_h
        pred_box = self.concat((x1, y1, x2, y2))
        return pred_box