# Copyright 2021 Huawei Technologies Co., Ltd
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
""" Networks """
import functools
import mindspore.nn as nn
from mindspore.common import initializer as init
from torch.optim import lr_scheduler

from .common import ReflectionPad2d, InstanceNorm2d
from .resnet import ResnetBlock, ResnetGenerator
from .unet import UnetSkipConnectionBlock, UnetGenerator
from .discriminators import NLayerDiscriminator, PixelDiscriminator


def get_norm_layer(norm_type='instance'):
    if norm_type == 'batch':
        norm_layer = functools.partial(nn.BatchNorm2d, affine=True)
    elif norm_type == 'instance':
        norm_layer = functools.partial(InstanceNorm2d,
                                       affine=False,
                                       track_running_stats=True)
    elif norm_type == 'none':
        norm_layer = None
    else:
        raise NotImplementedError('normalization layer [%s] is not found' %
                                  norm_type)
    return norm_layer


def get_scheduler(optimizer, opt):
    if opt.lr_policy == 'lambda':

        def lambda_rule(epoch):
            lr_l = 1.0 - max(0, epoch + 1 + opt.epoch_count -
                             opt.niter) / float(opt.niter_decay + 1)
            return lr_l

        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)
    elif opt.lr_policy == 'step':
        scheduler = lr_scheduler.StepLR(optimizer,
                                        step_size=opt.lr_decay_iters,
                                        gamma=0.1)
    elif opt.lr_policy == 'plateau':
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer,
                                                   mode='min',
                                                   factor=0.2,
                                                   threshold=0.01,
                                                   patience=5)
    elif opt.lr_policy == 'cosine':
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer,
                                                   T_max=opt.niter,
                                                   eta_min=0)
    else:
        return NotImplementedError(
            'learning rate policy [%s] is not implemented', opt.lr_policy)
    return scheduler


def init_weights(net, init_type='normal', init_gain=0.02):
    for _, cell in net.cells_and_names():
        if isinstance(cell, (nn.Conv2d, nn.Conv2dTranspose)):
            if init_type == 'normal':
                cell.weight.set_data(
                    init.initializer(init.Normal(init_gain),
                                     cell.weight.shape))
            elif init_type == 'xavier':
                cell.weight.set_data(
                    init.initializer(init.XavierUniform(init_gain),
                                     cell.weight.shape))
            elif init_type == 'kaiming':
                cell.weight.set_data(
                    init.initializer(init.HeUniform(init_gain),
                                     cell.weight.shape))
            else:
                raise NotImplementedError(
                    'initialization method [%s] is not implemented' %
                    init_type)
        elif isinstance(cell, InstanceNorm2d):
            cell.gamma.set_data(init.initializer('ones', cell.gamma.shape))
            cell.beta.set_data(init.initializer('zeros', cell.beta.shape))


def init_net(net, init_type='normal', init_gain=0.02):
    init_weights(net, init_type, init_gain=init_gain)
    return net


def define_G(input_nc,
             output_nc,
             ngf,
             netG,
             norm='batch',
             use_dropout=False,
             init_type='normal',
             init_gain=0.02,
             nnG=9):
    net = None
    norm_layer = get_norm_layer(norm_type=norm)

    if netG == 'resnet_9blocks':
        net = ResnetGenerator(input_nc,
                              output_nc,
                              ngf,
                              norm_layer=norm_layer,
                              use_dropout=use_dropout,
                              n_blocks=9)
    elif netG == 'resnet_6blocks':
        net = ResnetGenerator(input_nc,
                              output_nc,
                              ngf,
                              norm_layer=norm_layer,
                              use_dropout=use_dropout,
                              n_blocks=6)
    elif netG == 'resnet_nblocks':
        net = ResnetGenerator(input_nc,
                              output_nc,
                              ngf,
                              norm_layer=norm_layer,
                              use_dropout=use_dropout,
                              n_blocks=nnG)
    elif netG == 'unet_128':
        net = UnetGenerator(input_nc,
                            output_nc,
                            7,
                            ngf,
                            norm_layer=norm_layer,
                            use_dropout=use_dropout)
    elif netG == 'unet_256':  #default for pix2pix
        net = UnetGenerator(input_nc,
                            output_nc,
                            8,
                            ngf,
                            norm_layer=norm_layer,
                            use_dropout=use_dropout)
    elif netG == 'unet_512':
        net = UnetGenerator(input_nc,
                            output_nc,
                            9,
                            ngf,
                            norm_layer=norm_layer,
                            use_dropout=use_dropout)
    elif netG == 'unet_ndown':
        net = UnetGenerator(input_nc,
                            output_nc,
                            nnG,
                            ngf,
                            norm_layer=norm_layer,
                            use_dropout=use_dropout)
    elif netG == 'partunet':
        net = PartUnet(input_nc,
                       output_nc,
                       nnG,
                       ngf,
                       norm_layer=norm_layer,
                       use_dropout=use_dropout)
    elif netG == 'partunet2':
        net = PartUnet2(input_nc,
                        output_nc,
                        nnG,
                        ngf,
                        norm_layer=norm_layer,
                        use_dropout=use_dropout)
    elif netG == 'combiner':
        net = Combiner(input_nc,
                       output_nc,
                       ngf,
                       norm_layer=norm_layer,
                       use_dropout=use_dropout,
                       n_blocks=2)
    else:
        raise NotImplementedError(
            'Generator model name [%s] is not recognized' % netG)
    return init_net(net, init_type, init_gain)


def define_D(input_nc,
             ndf,
             netD,
             n_layers_D=3,
             norm='batch',
             use_sigmoid=False,
             init_type='normal',
             init_gain=0.02):
    net = None
    norm_layer = get_norm_layer(norm_type=norm)

    if netD == 'basic':
        net = NLayerDiscriminator(input_nc,
                                  ndf,
                                  n_layers=3,
                                  norm_layer=norm_layer,
                                  use_sigmoid=use_sigmoid)
    elif netD == 'n_layers':
        net = NLayerDiscriminator(input_nc,
                                  ndf,
                                  n_layers_D,
                                  norm_layer=norm_layer,
                                  use_sigmoid=use_sigmoid)
    elif netD == 'pixel':
        net = PixelDiscriminator(input_nc,
                                 ndf,
                                 norm_layer=norm_layer,
                                 use_sigmoid=use_sigmoid)
    else:
        raise NotImplementedError(
            'Discriminator model name [%s] is not recognized' % net)
    return init_net(net, init_type, init_gain)


class Combiner(nn.Cell):
    def __init__(self,
                 input_nc,
                 output_nc,
                 ngf=64,
                 norm_layer=nn.BatchNorm2d,
                 use_dropout=False,
                 n_blocks=6,
                 padding_type='reflect'):
        assert (n_blocks >= 0)
        super(Combiner, self).__init__()
        self.input_nc = input_nc
        self.output_nc = output_nc
        self.ngf = ngf
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == InstanceNorm2d
        else:
            use_bias = norm_layer == InstanceNorm2d

        model = [
            ReflectionPad2d(((3, 3), (3, 3))),
            nn.Conv2d(input_nc,
                      ngf,
                      kernel_size=7,
                      padding=0,
                      pad_mode='pad',
                      has_bias=use_bias),
            norm_layer(ngf),
            nn.ReLU()
        ]

        for i in range(n_blocks):
            model += [
                ResnetBlock(ngf,
                            padding_type=padding_type,
                            norm_layer=norm_layer,
                            use_dropout=use_dropout,
                            use_bias=use_bias)
            ]

        model += [ReflectionPad2d(((3, 3), (3, 3)))]
        model += [
            nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0, pad_mode='pad')
        ]
        model += [nn.Tanh()]

        self.model = nn.SequentialCell(*model)

    def construct(self, input):
        return self.model(input)


class PartUnet(nn.Cell):
    def __init__(self,
                 input_nc,
                 output_nc,
                 num_downs,
                 ngf=64,
                 norm_layer=nn.BatchNorm2d,
                 use_dropout=False):
        super(PartUnet, self).__init__()

        # construct unet structure
        # 3 downs
        unet_block = UnetSkipConnectionBlock(ngf * 2,
                                             ngf * 4,
                                             input_nc=None,
                                             submodule=None,
                                             norm_layer=norm_layer,
                                             innermost=True)
        unet_block = UnetSkipConnectionBlock(ngf,
                                             ngf * 2,
                                             input_nc=None,
                                             submodule=unet_block,
                                             norm_layer=norm_layer)
        unet_block = UnetSkipConnectionBlock(output_nc,
                                             ngf,
                                             input_nc=input_nc,
                                             submodule=unet_block,
                                             outermost=True,
                                             norm_layer=norm_layer)

        self.model = unet_block

    def construct(self, input):
        return self.model(input)


class PartUnet2(nn.Cell):
    def __init__(self,
                 input_nc,
                 output_nc,
                 num_downs,
                 ngf=64,
                 norm_layer=nn.BatchNorm2d,
                 use_dropout=False):
        super(PartUnet2, self).__init__()

        # construct unet structure
        unet_block = UnetSkipConnectionBlock(ngf * 2,
                                             ngf * 2,
                                             input_nc=None,
                                             submodule=None,
                                             norm_layer=norm_layer,
                                             innermost=True)
        for i in range(num_downs - 3):
            unet_block = UnetSkipConnectionBlock(ngf * 2,
                                                 ngf * 2,
                                                 input_nc=None,
                                                 submodule=unet_block,
                                                 norm_layer=norm_layer,
                                                 use_dropout=use_dropout)
        unet_block = UnetSkipConnectionBlock(ngf,
                                             ngf * 2,
                                             input_nc=None,
                                             submodule=unet_block,
                                             norm_layer=norm_layer)
        unet_block = UnetSkipConnectionBlock(output_nc,
                                             ngf,
                                             input_nc=input_nc,
                                             submodule=unet_block,
                                             outermost=True,
                                             norm_layer=norm_layer)

        self.model = unet_block

    def construct(self, input):
        return self.model(input)
