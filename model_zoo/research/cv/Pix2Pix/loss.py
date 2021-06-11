import mindspore.nn as nn
import mindspore.ops as ops
from mindspore.ops import functional as F
import mindspore.ops.operations as P
from mindspore.parallel._utils import (_get_device_num, _get_gradients_mean, _get_parallel_mode)
from mindspore.context import ParallelMode
from mindspore.nn.wrap.grad_reducer import DistributedGradReducer
from mindspore.nn.loss.loss import _Loss


# kejia_v3——使用SigmoidCrossEntropyWithLogits

class SigmoidCrossEntropyWithLogits(nn.loss.loss._Loss):
    def __init__(self):
        super(SigmoidCrossEntropyWithLogits, self).__init__()
        self.cross_entropy = P.SigmoidCrossEntropyWithLogits()

    def construct(self, data, label):
        x = self.cross_entropy(data, label)
        return self.get_loss(x)

class D_Loss(_Loss):
    def __init__(self, reduction="mean"):
        super(D_Loss, self).__init__(reduction)
        self.sig = SigmoidCrossEntropyWithLogits()
        self.ones = ops.OnesLike()
        self.zeros = ops.ZerosLike()
        self.LAMBDA_Dis = 0.5

    def construct(self, pred1, pred0):
        loss = self.sig(pred1, self.ones(pred1)) + self.sig(pred0, self.zeros(pred0))
        dis_loss = loss * self.LAMBDA_Dis
        return dis_loss


class D_WithLossCell(nn.Cell):
    def __init__(self, backbone, loss_fn):
        super(D_WithLossCell, self).__init__(auto_prefix=True)
        self.netD = backbone.netD
        self.netG = backbone.netG
        self._loss_fn = loss_fn

    def construct(self, realA, realB):
        fakeB = self.netG(realA)
        pred1 = self.netD(realA, realB)
        pred0 = self.netD(realA, fakeB)
        return self._loss_fn(pred1, pred0)


class G_Loss(_Loss):
    def __init__(self, reduction="mean"):
        super(G_Loss, self).__init__(reduction)
        self.sig = SigmoidCrossEntropyWithLogits()
        self.l1_loss = nn.L1Loss()
        self.ones = ops.OnesLike()
        self.LAMBDA_GAN = 1
        self.LAMBDA_L1 = 100

    def construct(self, fakeB, realB, pred0):
        loss_1 = self.sig(pred0, self.ones(pred0))
        loss_2 = self.l1_loss(fakeB, realB)
        loss = loss_1 * self.LAMBDA_GAN + loss_2 * self.LAMBDA_L1
        return loss


class G_WithLossCell(nn.Cell):
    def __init__(self, backbone, loss_fn):
        super(G_WithLossCell, self).__init__(auto_prefix=True)
        self.netD = backbone.netD
        self.netG = backbone.netG
        self._loss_fn = loss_fn

    def construct(self, realA, realB):
        fakeB = self.netG(realA)
        pred0 = self.netD(realA, fakeB)
        return self._loss_fn(fakeB, realB, pred0)


class TrainOneStepCell(nn.Cell):
    def __init__(self, loss_netD, loss_netG, optimizerD, optimizerG, sens=1, auto_prefix=True):
        super(TrainOneStepCell, self).__init__(auto_prefix=auto_prefix)
        self.loss_netD = loss_netD        # loss network
        self.loss_netD.set_grad()
        self.loss_netD.add_flags(defer_inline=True)

        self.loss_netG = loss_netG
        self.loss_netG.set_grad()
        self.loss_netG.add_flags(defer_inline=True)

        self.weights_G = optimizerG.parameters
        self.optimizerG = optimizerG
        self.weights_D = optimizerD.parameters
        self.optimizerD = optimizerD

        self.grad = ops.GradOperation(get_by_list=True, sens_param=True)
        self.sens = sens

        # 并行处理的定义
        self.reducer_flag = False
        self.grad_reducer_G = F.identity
        self.grad_reducer_D = F.identity
        self.parallel_mode = _get_parallel_mode()
        if self.parallel_mode in (ParallelMode.DATA_PARALLEL, ParallelMode.HYBRID_PARALLEL):
            self.reducer_flag = True
        if self.reducer_flag:
            mean = _get_gradients_mean()
            degree = _get_device_num()
            self.grad_reducer_G = DistributedGradReducer(self.weights_G, mean, degree)
            self.grad_reducer_D = DistributedGradReducer(self.weights_D, mean, degree)

    def set_sens(self, value):
        self.sens = value

    def construct(self, realA, realB):
        d_loss = self.loss_netD(realA, realB)
        g_loss = self.loss_netG(realA, realB)

        d_sens = ops.Fill()(ops.DType()(d_loss), ops.Shape()(d_loss), self.sens)
        d_grads = self.grad(self.loss_netD, self.weights_D)(realA, realB, d_sens)
        d_res = ops.depend(d_loss, self.optimizerD(d_grads))

        g_sens = ops.Fill()(ops.DType()(g_loss), ops.Shape()(g_loss), self.sens)
        g_grads = self.grad(self.loss_netG, self.weights_G)(realA, realB, g_sens)
        g_res = ops.depend(g_loss, self.optimizerG(g_grads))
        return d_res, g_res

# kejia_v3——之前用BCEWithLogitsLoss()
'''
class D_Loss(_Loss):
    def __init__(self, reduction="mean"):
        super(D_Loss, self).__init__(reduction)
        self.bce = nn.BCEWithLogitsLoss()
        self.ones = ops.OnesLike()
        self.zeros = ops.ZerosLike()
        self.LAMBDA_Dis = 0.5

    def construct(self, pred1, pred0):
        loss = self.bce(pred1, self.ones(pred1)) + self.bce(pred0, self.zeros(pred0))
        dis_loss = loss * self.LAMBDA_Dis
        return dis_loss


class D_WithLossCell(nn.Cell):
    def __init__(self, backbone, loss_fn):
        super(D_WithLossCell, self).__init__(auto_prefix=True)
        self.netD = backbone.netD
        self.netG = backbone.netG
        self._loss_fn = loss_fn

    def construct(self, realA, realB):
        fakeB = self.netG(realA)
        pred1 = self.netD(realA, realB)
        pred0 = self.netD(realA, fakeB)
        return self._loss_fn(pred1, pred0)


class G_Loss(_Loss):
    def __init__(self, reduction="mean"):
        super(G_Loss, self).__init__(reduction)
        self.bce = nn.BCEWithLogitsLoss()
        self.l1_loss = nn.L1Loss()
        self.ones = ops.OnesLike()
        self.LAMBDA_GAN = 1
        self.LAMBDA_L1 = 100

    def construct(self, fakeB, realB, pred0):
        loss_1 = self.bce(pred0, self.ones(pred0))
        loss_2 = self.l1_loss(fakeB, realB)
        loss = loss_1 * self.LAMBDA_GAN + loss_2 * self.LAMBDA_L1
        return loss


class G_WithLossCell(nn.Cell):
    def __init__(self, backbone, loss_fn):
        super(G_WithLossCell, self).__init__(auto_prefix=True)
        self.netD = backbone.netD
        self.netG = backbone.netG
        self._loss_fn = loss_fn

    def construct(self, realA, realB):
        fakeB = self.netG(realA)
        pred0 = self.netD(realA, fakeB)
        return self._loss_fn(fakeB, realB, pred0)


class TrainOneStepCell(nn.Cell):
    def __init__(self, loss_netD, loss_netG, optimizerD, optimizerG, sens=1.0, auto_prefix=True):
        super(TrainOneStepCell, self).__init__(auto_prefix=auto_prefix)
        self.loss_netD = loss_netD        # loss network
        self.loss_netD.set_grad()
        self.loss_netD.add_flags(defer_inline=True)

        self.loss_netG = loss_netG
        self.loss_netG.set_grad()
        self.loss_netG.add_flags(defer_inline=True)

        self.weights_G = optimizerG.parameters
        self.optimizerG = optimizerG
        self.weights_D = optimizerD.parameters
        self.optimizerD = optimizerD

        self.grad = ops.GradOperation(get_by_list=True, sens_param=True)
        self.sens = sens

        # 并行处理的定义
        self.reducer_flag = False
        self.grad_reducer_G = F.identity
        self.grad_reducer_D = F.identity
        self.parallel_mode = _get_parallel_mode()
        if self.parallel_mode in (ParallelMode.DATA_PARALLEL, ParallelMode.HYBRID_PARALLEL):
            self.reducer_flag = True
        if self.reducer_flag:
            mean = _get_gradients_mean()
            degree = _get_device_num()
            self.grad_reducer_G = DistributedGradReducer(self.weights_G, mean, degree)
            self.grad_reducer_D = DistributedGradReducer(self.weights_D, mean, degree)

    def set_sens(self, value):
        self.sens = value

    def construct(self, realA, realB):
        d_loss = self.loss_netD(realA, realB)
        g_loss = self.loss_netG(realA, realB)

        d_sens = ops.Fill()(ops.DType()(d_loss), ops.Shape()(d_loss), self.sens)
        d_grads = self.grad(self.loss_netD, self.weights_D)(realA, realB, d_sens)
        d_res = ops.depend(d_loss, self.optimizerD(d_grads))

        g_sens = ops.Fill()(ops.DType()(g_loss), ops.Shape()(g_loss), self.sens)
        g_grads = self.grad(self.loss_netG, self.weights_G)(realA, realB, g_sens)
        g_res = ops.depend(g_loss, self.optimizerG(g_grads))
        return d_res, g_res
'''

    # kejia_v2
'''
class DG_Loss(_Loss):
    def __init__(self, reduction="mean"):
        super(DG_Loss,self).__init__(reduction)
        self.bce = nn.BCEWithLogitsLoss()
        self.l1_loss = nn.L1Loss()
        self.ones = ops.OnesLike()
        self.zeros = ops.ZerosLike()
        self.LAMBDA_Dis = 0.5
        self.LAMBDA_GAN = 1
        self.LAMBDA_L1 = 100

    def construct(self, img, pred):
        d_loss = self.bce(pred[1], self.ones(pred[1])) + self.bce(pred[0], self.zeros(pred[0]))
        dis_loss = d_loss * self.LAMBDA_Dis

        g_bce_loss = self.bce(pred[0], self.ones(pred[0]))
        g_l1_loss = self.l1_loss(img[0], img[1])
        gen_loss = g_bce_loss * self.LAMBDA_GAN + g_l1_loss * self.LAMBDA_L1

        return dis_loss, gen_loss


class DG_WithLossCell(nn.Cell):
    def __init__(self, backbone, loss_fn):
        super(DG_WithLossCell,self).__init__(auto_prefix=False)
        self._backbone = backbone
        self._loss_fn = loss_fn

    def construct(self, realA, realB):
        fakeB, pred0, pred1 = self._backbone(realA, realB)
        img_B = (fakeB, realB)
        pred = (pred0, pred1)
        return self._loss_fn(img_B, pred)


class TrainOneStepCell(nn.Cell):
    def __init__(self, loss_net, optimizerD, optimizerG, sens=1.0):
        super(TrainOneStepCell,self).__init__(auto_prefix=True)
        self.loss_net = loss_net  # loss network

        self.weights_G = optimizerG.parameters
        self.optimizerG = optimizerG
        self.weights_D = optimizerD.parameters
        self.optimizerD = optimizerD

        self.grad = C.GradOperation(get_by_list=True, sens_param=True)
        self.sens = sens

        # 并行处理的定义
        self.reducer_flag = False
        self.grad_reducer_G = F.identity
        self.grad_reducer_D = F.identity
        self.parallel_mode = _get_parallel_mode()
        if self.parallel_mode in (ParallelMode.DATA_PARALLEL,
                                  ParallelMode.HYBRID_PARALLEL):
            self.reducer_flag = True
        if self.reducer_flag:
            mean = _get_gradients_mean()
            degree = _get_device_num()
            self.grad_reducer_G = DistributedGradReducer(
                self.weights_G, mean, degree)
            self.grad_reducer_D = DistributedGradReducer(
                self.weights_D, mean, degree)

    # def set_sens(self, value):
    #     self.sens = value

    def construct(self, realA, realB):
        d_loss, g_loss = self.loss_net(realA, realB)

        d_sens = P.Fill()(P.DType()(d_loss), P.Shape()(d_loss), self.sens)
        d_grads = self.grad(self.loss_net, self.weights_D)(realA, realB, d_sens)
        d_res = F.depend(d_loss, self.optimizerD(d_grads))

        g_sens = P.Fill()(P.DType()(g_loss), P.Shape()(g_loss), self.sens)
        g_grads = self.grad(self.loss_net, self.weights_G)(realA, realB, g_sens)
        g_res = F.depend(g_loss, self.optimizerG(g_grads))
        return d_res, g_res
'''

# kejia_v1

# class D_Loss(_Loss):
#     def __init__(self, reduction="mean"):
#         super(D_Loss, self).__init__(reduction)
#         self.sig = SigmoidCrossEntropyWithLogits()
#         self.ones = ops.OnesLike()
#         self.zeros = ops.ZerosLike()
#         self.LAMBDA_Dis = 0.5
#
#     def construct(self, pred1, pred0):
#         loss = self.sig(pred1, self.ones(pred1)) + self.sig(pred0, self.zeros(pred0))
#         d_loss = loss * self.LAMBDA_Dis
#         return d_loss
#
#
# class D_WithLossCell(nn.Cell):
#     def __init__(self, backbone, loss_fn):
#         super(D_WithLossCell, self).__init__(auto_prefix=False)
#         self.backbone = backbone
#         self.loss_fn = loss_fn
#
#     def construct(self, x):
#         fakeB, pred1, pred0 = self.backbone(x)
#         return self.loss_fn(pred1, pred0)
#
#
#
#
# class G_Loss(_Loss):
#     def __init__(self, reduction="mean"):
#         super(G_Loss, self).__init__(reduction)
#         self.sig = SigmoidCrossEntropyWithLogits()
#         self.l1_loss = nn.L1Loss()
#         self.ones = ops.OnesLike()
#         self.LAMBDA_GAN = 1
#         self.LAMBDA_L1 = 100
#
#     def construct(self, img, pred0):
#         loss_1 = self.sig(pred0, self.ones(pred0))
#         loss_2 = self.l1_loss(img[0], img[1])
#         loss = loss_1*self.LAMBDA_GAN + loss_2*self.LAMBDA_L1
#         return loss
#
#
# class G_WithLossCell(nn.Cell):
#     def __init__(self, backbone, loss_fn):
#         super(G_WithLossCell, self).__init__(auto_prefix=False)
#         self.backbone = backbone
#         self.loss_fn = loss_fn
#
#     def construct(self, x):
#         realB = x[1]
#         fakeB, pred1, pred0 = self.backbone(x)
#         img_B = (realB, fakeB)
#         return self.loss_fn(img_B, pred0)

#
# class TrainOneStepCell(nn.Cell):
#     def __init__(
#             self,
#             netG: G_WithLossCell,
#             netD: D_WithLossCell,
#             optimizerG: nn.Optimizer,
#             optimizerD: nn.Optimizer,
#             sens=1.0,
#             auto_prefix=True,
#     ):
#         super(TrainOneStepCell, self).__init__(auto_prefix=auto_prefix)
#         self.netG = netG
#         self.netG.set_grad()
#         self.netG.add_flags(defer_inline=True)
#
#         self.netD = netD
#         self.netD.set_grad()
#         self.netD.add_flags(defer_inline=True)
#
#         self.weights_G = optimizerG.parameters
#         self.optimizerG = optimizerG
#         self.weights_D = optimizerD.parameters
#         self.optimizerD = optimizerD
#
#         self.grad = C.GradOperation(get_by_list=True, sens_param=True)
#
#         self.sens = sens
#         # 并行处理的定义
#         self.reducer_flag = False
#         self.grad_reducer_G = F.identity
#         self.grad_reducer_D = F.identity
#         self.parallel_mode = _get_parallel_mode()
#         if self.parallel_mode in (ParallelMode.DATA_PARALLEL,
#                                   ParallelMode.HYBRID_PARALLEL):
#             self.reducer_flag = True
#         if self.reducer_flag:
#             mean = _get_gradients_mean()
#             degree = _get_device_num()
#             self.grad_reducer_G = DistributedGradReducer(
#                 self.weights_G, mean, degree)
#             self.grad_reducer_D = DistributedGradReducer(
#                 self.weights_D, mean, degree)
#
#     # 训练判别器
#     def trainD(self, real_data, latent_code, loss, loss_net, grad, optimizer,
#                weights, grad_reducer):
#         sens = P.Fill()(P.DType()(loss), P.Shape()(loss), self.sens)
#         grads = grad(loss_net, weights)(real_data, latent_code, sens)
#         grads = grad_reducer(grads)
#         return F.depend(loss, optimizer(grads))
#
#     # 训练生成器
#     def trainG(self, real_data, latent_code, loss, loss_net, grad, optimizer, weights,
#                grad_reducer):
#         sens = P.Fill()(P.DType()(loss), P.Shape()(loss), self.sens)
#         grads = grad(loss_net, weights)(real_data, latent_code, sens)
#         grads = grad_reducer(grads)
#         return F.depend(loss, optimizer(grads))
#
#     def construct(self, x):
#         loss_D = self.netD(x)
#         loss_G = self.netG(x)
#         d_out = self.trainD(x[1], x[0], loss_D, self.netD, self.grad, self.optimizerD, self.weights_D, self.grad_reducer_D)
#         g_out = self.trainG(x[1], x[0], loss_G, self.netG, self.grad, self.optimizerG, self.weights_G, self.grad_reducer_G)
#
#         return d_out, g_out

