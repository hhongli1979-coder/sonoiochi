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
""" losses """
import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.ops.operations as P

from mindspore import Tensor


class GeneratorLoss(nn.Cell):
    """ GeneratorLoss """
    def __init__(self, netD, netSubD, netDT1, netDT2, netLine1, netLine2,
                 criterionGAN, opt, getLocalParts, getaddw, criterionL1,
                 loss_names):
        super(GeneratorLoss, self).__init__()
        self.netD = netD
        self.netSubD = netSubD
        self.netDT1 = netDT1
        self.netDT2 = netDT2
        self.netLine1 = netLine1
        self.netLine2 = netLine2
        self.criterionGAN = criterionGAN
        self.unsqueeze = ops.ExpandDims()
        self.reduce_sum = ops.ReduceSum()
        self.opt = opt
        self.getLocalParts = getLocalParts

        self.getaddw = getaddw

        self.criterionL1 = criterionL1
        self.loss_names = loss_names

    def construct(self, real_A, fake_B, real_B, sub_fake_B, sub_real_B):
        """ construct """
        # First, G(A) should fake the discriminator
        fake_AB = ops.Concat()((real_A, fake_B), 1)
        pred_fake = self.netD(fake_AB)
        self.loss_G_GAN = self.criterionGAN(pred_fake, True)
        if self.opt.discriminator_local:
            fake_AB_parts = self.getLocalParts(fake_AB)
            local_names = [
                'DLEyel', 'DLEyer', 'DLNose', 'DLMouth', 'DLHair', 'DLBG'
            ]
            self.loss_G_GAN_local = 0
            for i in range(len(fake_AB_parts)):
                # net = getattr(self, 'net' + local_names[i])
                net = self.netSubD[local_names[i]]
                pred_fake_tmp = net(fake_AB_parts[i])
                addw = self.getaddw(local_names[i])
                self.loss_G_GAN_local = self.loss_G_GAN_local + self.criterionGAN(
                    pred_fake_tmp, True) * addw
            if self.opt.gan_loss_strategy == 1:
                self.loss_G_GAN = (self.loss_G_GAN + self.loss_G_GAN_local) / (
                    len(fake_AB_parts) + 1)
            elif self.opt.gan_loss_strategy == 2:
                self.loss_G_GAN_local = self.loss_G_GAN_local * 0.25
                self.loss_G_GAN = self.loss_G_GAN + self.loss_G_GAN_local

        # Second, G(A) = B
        if not self.opt.no_l1_loss:
            self.loss_G_L1 = self.criterionL1(fake_B,
                                              real_B) * self.opt.lambda_L1

        if self.opt.use_local and not self.opt.no_G_local_loss:
            local_names = ['eyel', 'eyer', 'nose', 'mouth', 'hair', 'bg']
            self.loss_G_local = 0
            for i in range(len(local_names)):
                # fakeblocal = getattr(self, 'fake_B_' + local_names[i])
                fakeblocal = sub_fake_B[local_names[i]]
                # realblocal = getattr(self, 'real_B_' + local_names[i])
                realblocal = sub_real_B[local_names[i]]
                addw = self.getaddw(local_names[i])
                self.loss_G_local = self.loss_G_local + self.criterionL1(
                    fakeblocal, realblocal) * self.opt.lambda_local * addw

        # Third, distance transform loss (chamfer matching)
        if fake_B.shape[1] == 3:
            tmp = fake_B[:, 0,
                         ...] * 0.299 + fake_B[:, 1,
                                               ...] * 0.587 + fake_B[:, 2,
                                                                     ...] * 0.114
            fake_B_gray = self.unsqueeze(tmp, 1)
        else:
            fake_B_gray = fake_B
        if real_B.shape[1] == 3:
            tmp = real_B[:, 0,
                         ...] * 0.299 + real_B[:, 1,
                                               ...] * 0.587 + real_B[:, 2,
                                                                     ...] * 0.114
            real_B_gray = self.unsqueeze(tmp, 1)
        else:
            real_B_gray = real_B

        # d_CM(a_i,G(p_i))
        self.dt1 = self.netDT1(fake_B_gray)
        self.dt2 = self.netDT2(fake_B_gray)
        dt1 = self.dt1 / 2.0 + 0.5  #[-1,1]->[0,1]
        dt2 = self.dt2 / 2.0 + 0.5

        bs = real_B_gray.shape[0]
        real_B_gray_line1 = self.netLine1(real_B_gray)
        real_B_gray_line2 = self.netLine2(real_B_gray)
        self.loss_G_chamfer = (
            self.reduce_sum(dt1[(real_B_gray < 0) &
                                (real_B_gray_line1 < 0)], 1) +
            self.reduce_sum(dt2[(real_B_gray >= 0) & (real_B_gray_line2 >= 0)],
                            1)) / bs * self.opt.lambda_chamfer

        # d_CM(G(p_i),a_i)
        dt1gt = self.dt1gt
        dt2gt = self.dt2gt
        self.dt1gt = (self.dt1gt - 0.5) * 2
        self.dt2gt = (self.dt2gt - 0.5) * 2

        fake_B_gray_line1 = self.netLine1(fake_B_gray)
        fake_B_gray_line2 = self.netLine2(fake_B_gray)
        self.loss_G_chamfer2 = (self.reduce_sum(
            dt1gt[(fake_B_gray < 0) &
                  (fake_B_gray_line1 < 0)], 1) + self.reduce_sum(
                      dt2gt[(fake_B_gray >= 0) & (fake_B_gray_line2 >= 0)],
                      1)) / bs * self.opt.lambda_chamfer2

        self.loss_G = self.loss_G_GAN
        if 'G_L1' in self.loss_names:
            self.loss_G = self.loss_G + self.loss_G_L1
        if 'G_local' in self.loss_names:
            self.loss_G = self.loss_G + self.loss_G_local
        if 'G_chamfer' in self.loss_names:
            self.loss_G = self.loss_G + self.loss_G_chamfer
        if 'G_chamfer2' in self.loss_names:
            self.loss_G = self.loss_G + self.loss_G_chamfer2

        return self.loss_G


class DiscriminatorLoss(nn.Cell):
    """ DiscriminatorLoss """
    def __init__(self, opt, netD, netSubD, criterionGAN, getLocalParts,
                 getaddw):
        super(DiscriminatorLoss, self).__init__()
        self.opt = opt
        self.netD = netD
        self.netSubD = netSubD
        self.criterionGAN = criterionGAN
        self.getLocalParts = getLocalParts
        self.getaddw = getaddw

    def construct(self, fake_AB_pool, real_A, real_B, fake_B):
        # Fake
        # stop backprop to the generator by detaching fake_B
        fake_AB = fake_AB_pool.query(
            ops.Concat()((real_A, fake_B), 1)
        )  # we use conditional GANs; we need to feed both input and output to the discriminator
        pred_fake = self.netD(ops.functional.stop_gradient(fake_AB))
        self.loss_D_fake = self.criterionGAN(pred_fake, False)
        if self.opt.discriminator_local:
            fake_AB_parts = self.getLocalParts(fake_AB)
            local_names = [
                'DLEyel', 'DLEyer', 'DLNose', 'DLMouth', 'DLHair', 'DLBG'
            ]
            self.loss_D_fake_local = 0
            for i in range(len(fake_AB_parts)):
                net = self.netSubD[local_names[i]]
                pred_fake_tmp = net(
                    ops.functional.stop_gradient(fake_AB_parts[i]))
                addw = self.getaddw(local_names[i])
                self.loss_D_fake_local = self.loss_D_fake_local + self.criterionGAN(
                    pred_fake_tmp, False) * addw
            self.loss_D_fake = self.loss_D_fake + self.loss_D_fake_local

        # Real
        real_AB = ops.Concat()((real_A, real_B), 1)
        pred_real = self.netD(real_AB)
        self.loss_D_real = self.criterionGAN(pred_real, True)
        if self.opt.discriminator_local:
            real_AB_parts = self.getLocalParts(real_AB)
            local_names = [
                'DLEyel', 'DLEyer', 'DLNose', 'DLMouth', 'DLHair', 'DLBG'
            ]
            self.loss_D_real_local = 0
            for i in range(len(real_AB_parts)):
                net = self.netSubD[local_names[i]]
                pred_real_tmp = net(real_AB_parts[i])
                addw = self.getaddw(local_names[i])
                self.loss_D_real_local = self.loss_D_real_local + self.criterionGAN(
                    pred_real_tmp, True) * addw
            self.loss_D_real = self.loss_D_real + self.loss_D_real_local

        # Combined loss
        self.loss_D = (self.loss_D_fake + self.loss_D_real) * 0.5

        return self.loss_D
