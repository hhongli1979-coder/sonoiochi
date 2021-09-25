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
import os
import mindspore.ops as ops
import numpy as np
from abc import ABC, abstractmethod
from mindspore import dtype as mstype
from mindspore import load_checkpoint, load_param_into_net, save_checkpoint

from .common import ConstantPad2d
from .networks import get_scheduler


class BaseModel(ABC):
    def __init__(self, opt):
        self.opt = opt
        self.max = ops.Maximum()
        self.min = ops.Minimum()
        self.isTrain = opt.isTrain
        self.save_dir = os.path.join(opt.checkpoints_dir, opt.name)
        self.auxiliary_dir = os.path.join(opt.checkpoints_dir,
                                          opt.auxiliary_root)
        self.loss_names = []
        self.model_names = []
        self.visual_names = []
        self.image_paths = []
        self.ones = ops.Ones()

    # set requies_grad=Fasle to avoid computation
    def set_requires_grad(self, nets, requires_grad=False):
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.get_parameters():
                    param.requires_grad = requires_grad

    def masked(self, A, mask):
        return (A / 2 + 0.5) * mask * 2 - 1

    def inverse_mask(self, mask):
        return self.ones(mask.shape, mstype.float32) - mask

    @abstractmethod
    def set_input(self, input):
        pass

    @abstractmethod
    def optimize_parameters(self):
        pass

    @abstractmethod
    def test(self):
        pass

    @abstractmethod
    def eval(self):
        pass

    # load and print networks; create schedulers
    def setup(self, opt, parser=None):
        # if self.isTrain:
        # self.schedulers = [
        #     get_scheduler(optimizer, opt) for optimizer in self.optimizers
        # ]

        if not self.isTrain or opt.continue_train:
            self.load_networks(opt.which_epoch)
        if self.isTrain:
            self.load_auxiliary_networks()
        self.print_networks(opt.verbose)

    # print network information
    def print_networks(self, verbose):
        print('---------- Networks initialized -------------')
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, 'net' + name)
                num_params = 0
                for param in net.get_parameters():
                    num_params += param.size
                if verbose:
                    print(net)
                print('[Network %s] Total number of parameters : %.3f M' %
                      (name, num_params / 1e6))
        print('-----------------------------------------------')

    def save_networks(self, which_epoch):
        for name in self.model_names:
            if isinstance(name, str):
                save_filename = '%s_net_%s.ckpt' % (which_epoch, name)
                save_path = os.path.join(self.save_dir, save_filename)
                net = getattr(self, 'net' + name)

                save_checkpoint(net, save_path)

    # load models from the disk
    def load_networks(self, which_epoch):
        gen_name = os.path.join(self.save_dir, '%s_net_gen.pt' % (which_epoch))
        if os.path.exists(gen_name):
            self.load_networks2(which_epoch)
            return
        for name in self.model_names:
            if isinstance(name, str):
                load_filename = '%s_net_%s.ckpt' % (which_epoch, name)
                load_path = os.path.join(self.save_dir, load_filename)
                net = getattr(self, 'net' + name)
                print('loading the model from %s' % load_path)
                # if you are using PyTorch newer than 0.4 (e.g., built from
                # GitHub source), you can remove str() on self.device
                state_dict = load_checkpoint(load_path)
                if hasattr(state_dict, '_metadata'):
                    del state_dict._metadata

                # patch InstanceNorm checkpoints prior to 0.4
                for key in list(state_dict.keys()):
                    self.__patch_instance_norm_state_dict(
                        state_dict, net, key.split('.'))
                load_param_into_net(net, state_dict)

    def load_networks2(self, which_epoch):
        gen_name = os.path.join(self.save_dir, '%s_net_gen.pt' % (which_epoch))
        gen_state_dict = load_checkpoint(gen_name)
        if self.isTrain:
            dis_name = os.path.join(self.save_dir,
                                    '%s_net_dis.pt' % (which_epoch))
            dis_state_dict = load_checkpoint(dis_name)
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, 'net' + name)
                if name[0] == 'G':
                    print('loading the model from %s' % gen_name)
                    state_dict = gen_state_dict[name]
                elif name[0] == 'D':
                    print('loading the model from %s' % dis_name)
                    state_dict = dis_state_dict[name]

                if hasattr(state_dict, '_metadata'):
                    del state_dict._metadata
                # patch InstanceNorm checkpoints prior to 0.4
                for key in list(state_dict.keys()):
                    self.__patch_instance_norm_state_dict(
                        state_dict, net, key.split('.'))
                load_param_into_net(net, state_dict)

    def partCombiner2_bg(self,
                         eyel,
                         eyer,
                         nose,
                         mouth,
                         hair,
                         bg,
                         maskh,
                         maskb,
                         comb_op=1):
        if comb_op == 0:
            # use max pooling, pad black for eyes etc
            padvalue = -1
            hair = self.masked(hair, maskh)
            bg = self.masked(bg, maskb)
        else:
            # use min pooling, pad white for eyes etc
            padvalue = 1
            hair = self.addone_with_mask(hair, maskh)
            bg = self.addone_with_mask(bg, maskb)
        IMAGE_SIZE = self.opt.fineSize
        ratio = IMAGE_SIZE / 256
        EYE_W = self.opt.EYE_W * ratio
        EYE_H = self.opt.EYE_H * ratio
        NOSE_W = self.opt.NOSE_W * ratio
        NOSE_H = self.opt.NOSE_H * ratio
        MOUTH_W = self.opt.MOUTH_W * ratio
        MOUTH_H = self.opt.MOUTH_H * ratio
        bs, nc, _, _ = eyel.shape
        eyel_p = np.ones((bs, nc, IMAGE_SIZE, IMAGE_SIZE))
        eyer_p = np.ones((bs, nc, IMAGE_SIZE, IMAGE_SIZE))
        nose_p = np.ones((bs, nc, IMAGE_SIZE, IMAGE_SIZE))
        mouth_p = np.ones((bs, nc, IMAGE_SIZE, IMAGE_SIZE))
        for i in range(bs):
            center = self.center[i]  #x,y
            eyel_p[i] = ConstantPad2d(
                (int(center[0, 0] - EYE_W / 2),
                 int(IMAGE_SIZE - (center[0, 0] + EYE_W / 2)),
                 int(center[0, 1] - EYE_H / 2),
                 int(IMAGE_SIZE - (center[0, 1] + EYE_H / 2))),
                padvalue)(eyel[i])
            eyer_p[i] = ConstantPad2d(
                (int(center[1, 0] - EYE_W / 2),
                 int(IMAGE_SIZE - (center[1, 0] + EYE_W / 2)),
                 int(center[1, 1] - EYE_H / 2),
                 int(IMAGE_SIZE - (center[1, 1] + EYE_H / 2))),
                padvalue)(eyer[i])
            nose_p[i] = ConstantPad2d(
                (int(center[2, 0] - NOSE_W / 2),
                 int(IMAGE_SIZE - (center[2, 0] + NOSE_W / 2)),
                 int(center[2, 1] - NOSE_H / 2),
                 int(IMAGE_SIZE - (center[2, 1] + NOSE_H / 2))),
                padvalue)(nose[i])
            mouth_p[i] = ConstantPad2d(
                (int(center[3, 0] - MOUTH_W / 2),
                 int(IMAGE_SIZE - (center[3, 0] + MOUTH_W / 2)),
                 int(center[3, 1] - MOUTH_H / 2),
                 int(IMAGE_SIZE - (center[3, 1] + MOUTH_H / 2))),
                padvalue)(mouth[i])
        if comb_op == 0:
            eyes = self.max(eyel_p, eyer_p)
            eye_nose = self.max(eyes, nose_p)
            eye_nose_mouth = self.max(eye_nose, mouth_p)
            eye_nose_mouth_hair = self.max(hair, eye_nose_mouth)
            result = self.max(bg, eye_nose_mouth_hair)
        else:
            eyes = self.min(eyel_p, eyer_p)
            eye_nose = self.min(eyes, nose_p)
            eye_nose_mouth = self.min(eye_nose, mouth_p)
            eye_nose_mouth_hair = self.min(hair, eye_nose_mouth)
            result = self.min(bg, eye_nose_mouth_hair)
        return result

    def getLocalParts(self, fakeAB):
        bs, nc, _, _ = fakeAB.shape  #dtype torch.float32
        ncr = nc // self.opt.output_nc
        ratio = self.opt.fineSize // 256
        EYE_H = self.opt.EYE_H * ratio
        EYE_W = self.opt.EYE_W * ratio
        NOSE_H = self.opt.NOSE_H * ratio
        NOSE_W = self.opt.NOSE_W * ratio
        MOUTH_H = self.opt.MOUTH_H * ratio
        MOUTH_W = self.opt.MOUTH_W * ratio
        eyel = np.ones((bs, nc, EYE_H, EYE_W))
        eyer = np.ones((bs, nc, EYE_H, EYE_W))
        nose = np.ones((bs, nc, NOSE_H, NOSE_W))
        mouth = np.ones((bs, nc, MOUTH_H, MOUTH_W))
        for i in range(bs):
            center = self.center[i]
            eyel[i] = fakeAB[i, :, center[0, 1] - EYE_H // 2:center[0, 1] +
                             EYE_H // 2, center[0, 0] -
                             EYE_W // 2:center[0, 0] + EYE_W // 2]
            eyer[i] = fakeAB[i, :, center[1, 1] - EYE_H // 2:center[1, 1] +
                             EYE_H // 2, center[1, 0] -
                             EYE_W // 2:center[1, 0] + EYE_W // 2]
            nose[i] = fakeAB[i, :, center[2, 1] - NOSE_H // 2:center[2, 1] +
                             NOSE_H // 2, center[2, 0] -
                             NOSE_W // 2:center[2, 0] + NOSE_W // 2]
            mouth[i] = fakeAB[i, :, center[3, 1] - MOUTH_H // 2:center[3, 1] +
                              MOUTH_H // 2, center[3, 0] -
                              MOUTH_W // 2:center[3, 0] + MOUTH_W // 2]
        hair = (fakeAB / 2 + 0.5) * self.mask.repeat(
            1, ncr, 1, 1) * self.mask2.repeat(1, ncr, 1, 1) * 2 - 1
        bg = (fakeAB / 2 + 0.5) * (np.ones(fakeAB.shape) -
                                   self.mask2.repeat(1, ncr, 1, 1)) * 2 - 1
        return eyel, eyer, nose, mouth, hair, bg

    def getaddw(self, local_name):
        addw = 1
        if local_name in ['DLEyel', 'DLEyer', 'eyel', 'eyer']:
            addw = self.opt.addw_eye
        elif local_name in ['DLNose', 'nose']:
            addw = self.opt.addw_nose
        elif local_name in ['DLMouth', 'mouth']:
            addw = self.opt.addw_mouth
        elif local_name in ['DLHair', 'hair']:
            addw = self.opt.addw_hair
        elif local_name in ['DLBG', 'bg']:
            addw = self.opt.addw_bg
        return addw

    # load auxiliary net models from the disk
    def load_auxiliary_networks(self):
        for name in self.auxiliary_model_names:
            if isinstance(name, str):
                load_filename = '%s_net_%s.ckpt' % ('latest', name)
                load_path = os.path.join(self.auxiliary_dir, load_filename)
                net = getattr(self, 'net' + name)
                print('loading the model from %s' % load_path)
                state_dict = load_checkpoint(load_path)
                if hasattr(state_dict, '_metadata'):
                    del state_dict._metadata

                # patch InstanceNorm checkpoints prior to 0.4
                for key in list(state_dict.keys()):
                    self.__patch_instance_norm_state_dict(
                        state_dict, net, key.split('.'))
                load_param_into_net(net, state_dict)

    def __patch_instance_norm_state_dict(self, state_dict, module, keys, i=0):
        key = keys[i]
        if i + 1 == len(keys):  # at the end, pointing to a parameter/buffer
            if module.__class__.__name__.startswith('InstanceNorm') and \
                    (key == 'running_mean' or key == 'running_var'):
                if getattr(module, key) is None:
                    state_dict.pop('.'.join(keys))
            if module.__class__.__name__.startswith('InstanceNorm') and \
               (key == 'num_batches_tracked'):
                state_dict.pop('.'.join(keys))
        else:
            self.__patch_instance_norm_state_dict(state_dict,
                                                  getattr(module, key), keys,
                                                  i + 1)
