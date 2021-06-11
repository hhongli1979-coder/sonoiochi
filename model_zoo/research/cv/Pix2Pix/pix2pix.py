import mindspore.nn as nn
from generator_model import UnetGenerator
from discriminator_model import Discriminator
from init_w import init_weights

# kejia_v3
class Pix2Pix(nn.Cell):
    def __init__(self, discriminator, generator):
        super(Pix2Pix, self).__init__(auto_prefix=True)
        self.netD = discriminator
        self.netG = generator

    def construct(self, realA, realB):
        fakeB = self.netG(realA)
        return fakeB

def get_generator():
    """
    This class implements the CycleGAN model, for learning image-to-image translation without paired data.

    The model training requires '--dataset_mode unaligned' dataset.
    By default, it uses a '--netG resnet_9blocks' ResNet generator,
    a '--netD basic' discriminator (PatchGAN introduced by pix2pix),
    and a least-square GANs objective ('--gan_mode lsgan').
    """
    netG = UnetGenerator(in_planes=3, out_planes=3)
    init_weights(netG, init_type='normal', init_gain=0.02)
    return netG


def get_discriminator():
    """Return discriminator by args."""
    netD = Discriminator(in_planes=6, ndf=64, n_layers=3)
    init_weights(netD, init_type='normal', init_gain=0.02)
    return netD


# kejia_v2
# class Pix2Pix(nn.Cell):
#     def __init__(self, discriminator, generator):
#         super(Pix2Pix,self).__init__(auto_prefix=True)
#         self.netD = discriminator
#         self.netG = generator
#
#     def construct(self, realA, realB):
#         fakeB = self.netG(realA)
#         pred0 = self.netD(realA, fakeB)
#         pred1 = self.netD(realA, realB)
#         return fakeB, pred0, pred1



# kejia_v1
# class Pix2Pix(nn.Cell):
#     def __init__(self, netD, netG):
#         super(Pix2Pix, self).__init__(auto_prefix=True)
#         self.netG = netG
#         self.netD = netD
#
#     def construct(self, x):
#         # 训练过程
#         realA = x[0]
#         realB = x[1]
#         fakeB = self.netG(realA)
#         pred1 = self.netD(realA, realB)     #预测正样本得到PatchGAN
#         pred0 = self.netD(realA, fakeB)     #预测负样本得到PatchGAN
#         return (fakeB, pred1, pred0)





