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
import functools
import mindspore.nn as nn

from src.models.common import InstanceNorm2d


class PixelDiscriminator(nn.Cell):
    def __init__(self,
                 input_nc,
                 ndf=64,
                 norm_layer=nn.BatchNorm2d,
                 use_sigmoid=False):
        super(PixelDiscriminator, self).__init__()

        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == InstanceNorm2d
        else:
            use_bias = norm_layer == InstanceNorm2d

        self.net = [
            nn.Conv2d(input_nc,
                      ndf,
                      kernel_size=1,
                      stride=1,
                      padding=0,
                      pad_mode='pad'),
            nn.LeakyReLU(0.2),
            nn.Conv2d(ndf,
                      ndf * 2,
                      kernel_size=1,
                      stride=1,
                      padding=0,
                      pad_mode='pad',
                      has_bias=use_bias),
            norm_layer(ndf * 2),
            nn.LeakyReLU(0.2),
            nn.Conv2d(ndf * 2,
                      1,
                      kernel_size=1,
                      stride=1,
                      padding=0,
                      pad_mode='pad',
                      has_bias=use_bias)
        ]

        if use_sigmoid:
            self.net.append(nn.Sigmoid())

        self.net = nn.SequentialCell(*self.net)

    def construct(self, input):
        return self.net(input)
