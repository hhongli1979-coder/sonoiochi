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
from PIL import Image
import torchvision.transforms as transforms
import mindspore.dataset.vision.c_transforms as C_VISION
import mindspore.dataset.vision.py_transforms as P_VISION

from mindspore.dataset.transforms.c_transforms import Compose


class BaseDataset:
    def __init__(self):
        super(BaseDataset, self).__init__()

    def name(self):
        return 'BaseDataset'

    @staticmethod
    def modify_commandline_options(parser, is_train):
        return parser

    def initialize(self, opt):
        pass

    def __len__(self):
        return 0


def get_transform(opt):
    transform_list = []
    if opt.resize_or_crop == 'resize_and_crop':
        osize = [opt.loadSize, opt.fineSize]
        transform_list.append(C_VISION.Resize(osize, Image.BICUBIC))
        transform_list.append(C_VISION.RandomCrop(opt.fineSize))
    elif opt.resize_or_crop == 'crop':
        transform_list.append(C_VISION.RandomCrop(opt.fineSize))
    else:
        raise ValueError('--resize_or_crop %s is not a valid option.' %
                         opt.resize_or_crop)

    if opt.isTrain and not opt.no_flip:
        transform_list.append(C_VISION.RandomHorizontalFlip())

    transform_list += [
        P_VISION.ToTensor(),
        C_VISION.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        C_VISION.HWC2CHW()
    ]
    return Compose(transform_list)


def __print_size_warning(ow, oh, w, h):
    if not hasattr(__print_size_warning, 'has_printed'):
        print("The image size needs to be a multiple of 4. "
              "The loaded image size was (%d, %d), so it was adjusted to "
              "(%d, %d). This adjustment will be done to all images "
              "whose sizes are not multiples of 4" % (ow, oh, w, h))
        __print_size_warning.has_printed = True
