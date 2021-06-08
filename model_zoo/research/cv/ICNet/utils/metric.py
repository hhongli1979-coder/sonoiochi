"""Evaluation Metrics for Semantic Segmentation"""
# import torch
import numpy as np
import mindspore as ms
import mindspore.ops as ops

__all__ = ['SegmentationMetric', 'batch_pix_accuracy', 'batch_intersection_union']


class SegmentationMetric(object):
    """Computes pixAcc and mIoU metric scores
    #计算像素准确度和平均交并比
    """

    def __init__(self, nclass):
        super(SegmentationMetric, self).__init__()
        self.nclass = nclass
        self.reset()

    def update(self, pred, label):
        """Updates the internal evaluation result.

        Parameters
        ----------
        labels : 'NumpyArray' or list of `NumpyArray`
            The labels of the data.
        preds : 'NumpyArray' or list of `NumpyArray`
            Predicted values.
        """
        correct, labeled = batch_pix_accuracy(pred, label)
        inter, union = batch_intersection_union(pred, label, self.nclass)

        self.total_correct += correct
        self.total_label += labeled

        self.total_inter += inter
        self.total_union += union


    def get(self):
        """Gets the current evaluation result.

        Returns
        -------
        metrics : tuple of float
            pixAcc and mIoU
        """
        mean = ops.ReduceMean(keep_dims=False)
        pixAcc = 1.0 * self.total_correct / (2.220446049250313e-16 + self.total_label)  # remove c.spacing(1)
        IoU = 1.0 * self.total_inter / (2.220446049250313e-16 + self.total_union)

        mIoU = mean(IoU, axis=0)

        return pixAcc, mIoU

    def reset(self):
        """Resets the internal evaluation result to initial state."""
        zeros = ms.ops.Zeros()
        self.total_inter = zeros(self.nclass, ms.float32)
        self.total_union = zeros(self.nclass, ms.float32)
        self.total_correct = 0
        self.total_label = 0


def batch_pix_accuracy(output, target):
    """PixAcc"""

    predict = ms.ops.Argmax(output_type=ms.int32, axis=1)(output) + 1  # 索引加一等于类别
    # （1，19， 1024，2048）-->(1, 1024,2048)
    target = target + 1  # 索引加一等于类别

    typetrue = ms.float32
    cast = ops.Cast()
    sumtarget = ms.ops.ReduceSum()
    sumcorrect = ms.ops.ReduceSum()

    labeled = cast(target > 0, typetrue)
    pixel_labeled = sumtarget(labeled)  # 忽略0的像素点总和

    try:
        pixel_correct = sumcorrect(cast(predict == target, typetrue) * cast(target > 0, typetrue))  # 标记正确的像素和
    except:
        print("predict size: {}, target size: {}, ".format(predict.size(), target.size()))
    assert pixel_correct <= pixel_labeled, "Correct area should be smaller than Labeled"
    return pixel_correct, pixel_labeled


def batch_intersection_union(output, target, nclass):
    """mIoU"""
    # inputs are numpy array, output 4D, target 3D
    predict = ms.ops.Argmax(output_type=ms.int32, axis=1)(output) + 1  # [N,H,W]
    target = target.astype(ms.float32) + 1  # [N,H,W]

    typetrue = ms.float32
    cast = ops.Cast()
    predict = cast(predict, typetrue) * cast(target > 0, typetrue)
    intersection = cast(predict, typetrue) * cast(predict == target, typetrue)
    # areas of intersection and union
    # element 0 in intersection occur the main difference from np.bincount. set boundary to -1 is necessary.

    range = ms.Tensor([0.0, 20.0], ms.float32)
    hist = ops.HistogramFixedWidth(nclass + 1)
    area_inter = hist(intersection, range)
    area_pred = hist(predict, range)
    area_lab = hist(target, range)

    area_union = area_pred + area_lab - area_inter

    area_inter = area_inter[1:]
    area_union = area_union[1:]
    Sum = ms.ops.ReduceSum()
    assert Sum(cast(area_inter > area_union, typetrue)) == 0, "Intersection area should be smaller than Union area"
    return cast(area_inter, typetrue), cast(area_union, typetrue)
