"""
    Define Pix2Pix model.
"""
import mindspore.nn as nn
from generator_model import UnetGenerator
from discriminator_model import Discriminator
from init_w import init_weights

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
        Return a generator by args.
    """
    netG = UnetGenerator(in_planes=3, out_planes=3)
    init_weights(netG, init_type='normal', init_gain=0.02)
    return netG


def get_discriminator():
    """
        Return a discriminator by args.
    """
    netD = Discriminator(in_planes=6, ndf=64, n_layers=3)
    init_weights(netD, init_type='normal', init_gain=0.02)
    return netD
