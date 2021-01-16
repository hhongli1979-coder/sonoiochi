import mindspore.ops.functional as F
from mindspore.nn.loss.loss import _Loss
from mindspore.ops import operations as P
import mindspore.nn as nn

class SigmoidCrossEntropyWithLogits(_Loss):
    def __init__(self):
        super().__init__()
        self.cross_entropy = P.SigmoidCrossEntropyWithLogits()

    def construct(self, data, label):
        x = self.cross_entropy(data, label)
        return self.get_loss(x)

class GenWithLossCell(nn.Cell):
    def __init__(self, netG, netD, gan_loss,l1_loss, auto_prefix=True):
        super(GenWithLossCell, self).__init__(auto_prefix=auto_prefix)
        self.netG = netG
        self.netD = netD
        self.gan_loss = gan_loss
        self.l1_loss = l1_loss

    def construct(self, a, b):
        fake_b = self.netG(a)
        pred = self.netD(a, fake_b)
        loss_gan = self.gan_loss(pred, F.ones_like(pred))
        loss_l1 = self.l1_loss(b, fake_b) * 100
        loss_G = loss_l1 + loss_gan

        return loss_G


class DisWithLossCell(nn.Cell):
    def __init__(self, netG, netD, loss_fn, auto_prefix=True):
        super(DisWithLossCell, self).__init__(auto_prefix=auto_prefix)
        self.netG = netG
        self.netD = netD
        self.loss_fn = loss_fn

    def construct(self, a, b):
        pred_real = self.netD(a, b)
        real_loss = self.loss_fn(pred_real, F.ones_like(pred_real))
        fake_b = self.netG(a)
        pred_fake = self.netD(a, fake_b)
        fake_loss = self.loss_fn(pred_fake, F.zeros_like(pred_fake))
        loss_D = (real_loss + fake_loss) * 0.5

        return loss_D
