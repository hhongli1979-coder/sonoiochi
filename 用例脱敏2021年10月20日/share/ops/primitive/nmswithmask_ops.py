from torchvision.ops import nms
import numpy as np
from torch import from_numpy
import mindspore.ops.operations as op
from mindspore.common.tensor import Tensor
from mindspore.nn import Cell
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory


@wrap_op
class NMSWithMask(Cell):
    def __init__(self, iou_threshold):
        super().__init__()
        self.nms = op.NMSWithMask(iou_threshold)

    def construct(self, box_score):
        return self.nms(box_score)


class NMSWithMaskFactory(OpsFactory):
    def __init__(self, bbox_count, iou_threshold=0.5, dtype=np.float16):
        super().__init__(dtype=dtype)
        np.random.seed(5)
        self.boxes = np.random.rand(bbox_count, 4).astype(dtype)
        self.boxes[:, 2] += self.boxes[:, 0]
        self.boxes[:, 3] += self.boxes[:, 1]
        self.scores = np.random.rand(bbox_count).astype(dtype)
        self.scores = self.scores[np.argsort(-self.scores)]
        self.bbox_count = bbox_count
        self.iou_threshold = iou_threshold
        self.dtype = dtype

    def forward_pytorch_impl(self):
        boxes = from_numpy(self.boxes.astype(np.float32))
        scores = from_numpy(self.scores.astype(np.float32))
        out = nms(boxes, scores, self.iou_threshold)
        return out.detach().numpy().astype(self.dtype)

    def forward_mindspore_impl(self):
        box_score_np = np.hstack((self.boxes, self.scores.reshape(self.bbox_count, 1))).astype(
            self.dtype)
        box_score = Tensor(box_score_np)
        net = NMSWithMask(self.iou_threshold)
        output_boxes, indices, mask = net(box_score)
        indices_np = indices.asnumpy()
        return indices_np[mask.asnumpy()].astype(self.dtype)

    def forward_cmp(self):
        out_me = self.forward_mindspore_impl()
        out_torch = self.forward_pytorch_impl()
        allclose_nparray(out_torch, out_me, self.loss, self.loss)
