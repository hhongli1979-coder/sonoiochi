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
"""dncnn network define"""
import math
import numpy as np
from mindspore import nn
from mindspore.common import initializer as init
from src.utils import KaimingNormal


class DnCNN(nn.Cell):
    """DnCNN model define"""
    def __init__(self, depth=17, n_channels=64, image_channels=1, use_bnorm=True, kernel_size=3):
        super(DnCNN, self).__init__()
        kernel_size = 3
        padding = 1
        layers = []

        layers.append(
            nn.Conv2d(in_channels=image_channels, out_channels=n_channels, kernel_size=kernel_size, padding=padding,
                      has_bias=False, pad_mode='pad'))
        layers.append(nn.ReLU())
        for _ in range(depth - 2):
            bn_weight = np.clip(np.random.normal(scale=math.sqrt(2./9./64.)), -0.025, 0.025)
            layers.append(
                nn.Conv2d(in_channels=n_channels, out_channels=n_channels, kernel_size=kernel_size, padding=padding,
                          has_bias=False, pad_mode='pad'))
            layers.append(nn.BatchNorm2d(n_channels, eps=0.0001, momentum=0.1, gamma_init=bn_weight, beta_init='zeros'))
            layers.append(nn.ReLU())
        layers.append(
            nn.Conv2d(in_channels=n_channels, out_channels=image_channels, kernel_size=kernel_size, padding=padding,
                      has_bias=False, pad_mode='pad'))
        self.dncnn = nn.SequentialCell(layers)
        # default_recurisive_init(self)
        self.custom_init_weight()

    def construct(self, x):
        out = self.dncnn(x)
        return out

    def custom_init_weight(self):
        """
        Init the weight of Conv2d and Dense in the net.
        """
        for _, cell in self.cells_and_names():
            if isinstance(cell, nn.Conv2d):  # kaiming_normal
                cell.weight.set_data(init.initializer(
                    KaimingNormal(a=0, mode='fan_in', nonlinearity='leaky_relu'),
                    cell.weight.shape, cell.weight.dtype))
                if cell.bias is not None:
                    cell.bias.set_data(init.initializer(
                        'zeros', cell.bias.shape, cell.bias.dtype))
            elif isinstance(cell, nn.Dense):  # kaiming_normal
                cell.weight.set_data(init.initializer(
                    KaimingNormal(a=0, mode='fan_in', nonlinearity='leaky_relu'),
                    cell.weight.shape, cell.weight.dtype))
                if cell.bias is not None:
                    cell.bias.set_data(init.initializer(
                        'zeros', cell.bias.shape, cell.bias.dtype))
