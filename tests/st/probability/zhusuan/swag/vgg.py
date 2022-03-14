# Copyright 2020 Huawei Technologies Co., Ltd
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
""" VGG16 Network """

import math
import numpy as np
from mindspore import Tensor
import mindspore.nn as nn

def make_layers(cfg, batch_norm=False):
    layers = list()
    in_channels = 3
    for v in cfg:
        if v == "M":
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            conv2d = nn.Conv2d(in_channels=in_channels, out_channels=v, kernel_size=3, pad_mode='pad', padding=1, has_bias=True, weight_init='ones')
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(num_features=v, momentum=0.9), nn.ReLU()]
            else:
                layers += [conv2d, nn.ReLU()]
            in_channels = v
    return nn.SequentialCell(layers)


cfg = {
    16: [
        64,
        64,
        "M",
        128,
        128,
        "M",
        256,
        256,
        256,
        "M",
        512,
        512,
        512,
        "M",
        512,
        512,
        512,
        "M",
    ],
    19: [
        64,
        64,
        "M",
        128,
        128,
        "M",
        256,
        256,
        256,
        256,
        "M",
        512,
        512,
        512,
        512,
        "M",
        512,
        512,
        512,
        512,
        "M",
    ],
}


class VGG(nn.Cell):
    def __init__(self, num_classes=10, depth=16, batch_norm=True):
        super(VGG, self).__init__()
        self.features = make_layers(cfg[depth], batch_norm)
        self.flatten = nn.Flatten()
        self.classifier = nn.SequentialCell([
            nn.Dropout(keep_prob=0.5),
            nn.Dense(in_channels=512, out_channels=512),
            nn.ReLU(),
            nn.Dropout(keep_prob=0.5),
            nn.Dense(in_channels=512, out_channels=512),
            nn.ReLU(),
            nn.Dense(in_channels=512, out_channels=num_classes),
        ])

        for _, cell in self.cells_and_names():
            if isinstance(cell, nn.Conv2d):
                n = cell.kernel_size[0] * cell.kernel_size[1] * cell.out_channels
                cell.weight.set_data(Tensor(np.random.normal(0, math.sqrt(2.0 / n), cell.weight.shape), cell.weight.dtype))
                if cell.bias is not None:
                    cell.bias.set_data(Tensor(np.zeros(cell.bias.shape), cell.bias.dtype))

    def construct(self, x):
        x = self.features(x)
        x = self.flatten(x)
        x = self.classifier(x)
        return x