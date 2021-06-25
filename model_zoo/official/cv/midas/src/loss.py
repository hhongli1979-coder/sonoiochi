import mindspore
from mindspore import dtype as mstype
from mindspore import Tensor
import mindspore.nn as nn
from mindspore.ops import composite as C
import mindspore.ops as ops
import numpy as np
from mindspore import context


class reduction_batch_based(nn.Cell):
    def __init__(self):
        super(reduction_batch_based, self).__init__()
        self.ms_sum = ops.ReduceSum(keep_dims=False)

    def construct(self, image_loss, M):
        divisor = self.ms_sum(M)
        result = self.ms_sum(image_loss) / divisor
        # if divisor==0:
        #     return result*0
        # else:
        #     
        return result


class reduction_image_based(nn.Cell):
    def __init__(self):
        super(reduction_image_based, self).__init__()
        self.select = ops.Select()
        self.ms_sum = ops.ReduceSum(keep_dims=False)
        self.ones = ops.OnesLike()
        self.zeroslike = ops.ZerosLike()
        self.sort = ops.Sort()
        self.mean = ops.ReduceMean(keep_dims=False)

    def construct(self, image_loss, M):
        mask = M != 0
        input_z = self.ones(M)
        input_x = self.zeroslike(M)
        M = self.select(mask, M, input_z)
        image_loss = self.select(mask, image_loss, input_x)
        di = image_loss / M
        output = self.mean(di)
        return output


class compute_scale_and_shift(nn.Cell):
    def __init__(self):
        super(compute_scale_and_shift, self).__init__()
        self.ms_sum = ops.ReduceSum(keep_dims=False)
        self.zeroslike = ops.ZerosLike()
        self.select = ops.Select()
        self.ones = ops.OnesLike()

    def construct(self, prediction, target, mask):
        a_00 = self.ms_sum(mask * prediction * prediction, (1, 2))
        a_01 = self.ms_sum(mask * prediction, (1, 2))
        a_11 = self.ms_sum(mask, (1, 2))
        b_0 = self.ms_sum(mask * prediction * target, (1, 2))
        b_1 = self.ms_sum(mask * target, (1, 2))
        det = a_00 * a_11 - a_01 * a_01
        mask = det != 0
        input_y = self.zeroslike(det)
        input_z = self.ones(det)
        a_11 = self.select(mask, a_11, input_y)
        b_0 = self.select(mask, b_0, input_y)
        a_01 = self.select(mask, a_01, input_y)
        b_1 = self.select(mask, b_1, input_y)
        a_00 = self.select(mask, a_00, input_y)
        det = self.select(mask, det, input_z)
        x_0 = (a_11 * b_0 - a_01 * b_1) / det
        x_1 = (-a_01 * b_0 + a_00 * b_1) / det
        return x_0, x_1


class mse_loss(nn.Cell):
    def __init__(self, reduction='batch-based'):
        super(mse_loss, self).__init__()
        self.ms_sum = ops.ReduceSum(keep_dims=False)
        if reduction == 'batch-based':
            self.reduction = reduction_batch_based()
        else:
            self.reduction = reduction_image_based()

    def construct(self, prediction, target, mask):
        M = self.ms_sum(mask, (1, 2))
        res = prediction - target
        image_loss = self.ms_sum(mask * res * res, (1, 2))
        result = self.reduction(image_loss, 2 * M)
        return result


class MSELoss(nn.Cell):
    def __init__(self, reduction='batch-based'):
        super(MSELoss, self).__init__()
        self.ms_sum = ops.ReduceSum(keep_dims=False)
        self.zeroslike = ops.ZerosLike()
        self.loss = mse_loss(reduction)

    def construct(self, prediction, target, mask):
        return self.loss(prediction, target, mask)


class gradient_loss(nn.Cell):
    def __init__(self, reduction='batch-based'):
        super(gradient_loss, self).__init__()
        if reduction == 'batch-based':
            self.reduction = reduction_batch_based()
        else:
            self.reduction = reduction_image_based()
        self.ms_sum = ops.ReduceSum(keep_dims=False)
        self.abs = ops.Abs()

    def construct(self, prediction, target, mask):
        M = self.ms_sum(mask, (1, 2))
        diff = prediction - target
        diff = mask * diff
        grad_x = self.abs(diff[:, :, 1:] - diff[:, :, :-1])
        mask_x = mask[:, :, 1:] * mask[:, :, :-1]
        grad_x = mask_x * grad_x

        grad_y = self.abs(diff[:, 1:, :] - diff[:, :-1, :])
        mask_y = mask[:, 1:, :] * mask[:, :-1, :]
        grad_y = mask_y * grad_y

        image_loss = self.ms_sum(grad_x, (1, 2)) + self.ms_sum(grad_y, (1, 2))
        result = self.reduction(image_loss, M)
        return result


class GradientLoss(nn.Cell):
    def __init__(self, scales=4, reduction='batch-based'):
        super(GradientLoss, self).__init__()
        self.reduction = reduction
        self.scales = scales
        self.loss = gradient_loss(reduction)

    def construct(self, prediction, target, mask):
        total = 0
        for scale in range(self.scales):
            step = pow(2, scale)
            total += self.loss(prediction[:, ::step, ::step], target[:, ::step, ::step],
                               mask[:, ::step, ::step])
        return total


class ScaleAndShiftInvariantLoss(nn.Cell):
    def __init__(self, alpha=0.5, scales=4, reduction="batch-based"):
        super(ScaleAndShiftInvariantLoss, self).__init__()
        self.compute_scale_and_shift = compute_scale_and_shift()
        self.mse_loss = MSELoss(reduction=reduction)
        self.reshape = ops.Reshape()
        self.alpha = alpha
        self.regularization_loss = GradientLoss(scales=scales, reduction=reduction)

    def construct(self, prediction, mask,target):
        scale, shift = self.compute_scale_and_shift(prediction, target, mask)
        scale = self.reshape(scale, (-1, 1, 1))
        shift = self.reshape(shift, (-1, 1, 1))
        prediction_ssi = scale * prediction + shift
        total = self.mse_loss(prediction_ssi, target, mask)
        if self.alpha > 0:
            total += self.alpha * self.regularization_loss(prediction_ssi, target, mask)
        return total

# prediction =Tensor([[[1, 2, 3],
#          [4,  5,  6],
#          [7,  8, 9]],
#         [[1, 2, 3],
#         [4, 5, 6],
#         [7, 8, 9]],
#
#                           [[1, 2, 3],
#                            [4, 5, 6],
#                            [7, 8, 9]]], mstype.float32)
# target =Tensor([[[1, 3, 3],
#          [4,  5,  6],
#          [7,  8, 4]],
#         [[1, 2, 2],
#         [4, 5, 6],
#         [7, 8, 9]],
#
#                           [[1, 2, 3],
#                            [4, 1, 4],
#                            [7, 8, 9]]], mstype.float32)
# mask =Tensor([[[1, 1, 0],
#          [0, 0,  0],
#          [1,  1, 1]],
#         [[0, 0, 0],
#         [0, 0, 1],
#         [0, 0, 0]],
#
#                           [[1, 1, 0],
#                            [0,0, 0],
#                            [1, 1, 0]]], mstype.float32)
#
# context.set_context(mode=context.GRAPH_MODE, device_target="Ascend",device_id=5)
# loss=ScaleAndShiftInvariantLoss()
# result=loss(prediction,target,mask)
# print(result)
