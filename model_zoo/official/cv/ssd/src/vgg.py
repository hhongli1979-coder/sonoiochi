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

"""VGG16 backbone for SSD"""

from mindspore import nn


class VGG16(nn.Cell):
    def __init__(self):
        super(VGG16, self).__init__()

        # block1
        self.b1_1 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3)
        self.b1_2 = nn.ReLU()
        self.b1_3 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3)
        self.b1_4 = nn.ReLU()
        self.b1_5 = nn.MaxPool2d(kernel_size=2, stride=2, pad_mode='SAME')

        # block2
        self.b2_1 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3)
        self.b2_2 = nn.ReLU()
        self.b2_3 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3)
        self.b2_4 = nn.ReLU()
        self.b2_5 = nn.MaxPool2d(kernel_size=2, stride=2, pad_mode='SAME')

        # block3
        self.b3_1 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3)
        self.b3_2 = nn.ReLU()
        self.b3_3 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3)
        self.b3_4 = nn.ReLU()
        self.b3_5 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3)
        self.b3_6 = nn.ReLU()
        self.b3_7 = nn.MaxPool2d(kernel_size=2, stride=2, pad_mode='SAME')

        # block4
        self.b4_1 = nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3)
        self.b4_2 = nn.ReLU()
        self.b4_3 = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3)
        self.b4_4 = nn.ReLU()
        self.b4_5 = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3)
        self.b4_6 = nn.ReLU()
        self.b4_7 = nn.MaxPool2d(kernel_size=2, stride=2, pad_mode='SAME')

        # block5
        self.b5_1 = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3)
        self.b5_2 = nn.ReLU()
        self.b5_3 = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3)
        self.b5_4 = nn.ReLU()
        self.b5_5 = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3)
        self.b5_6 = nn.ReLU()
        self.b5_7 = nn.MaxPool2d(kernel_size=3, stride=1, pad_mode='SAME')

    def construct(self, x):
        # block1
        x = self.b1_1(x)  # 64
        x = self.b1_2(x)
        x = self.b1_3(x)  # 64
        x = self.b1_4(x)
        x = self.b1_5(x)

        # block2
        x = self.b2_1(x)  # 128
        x = self.b2_2(x)
        x = self.b2_3(x)  # 128
        x = self.b2_4(x)
        x = self.b2_5(x)

        # block3
        x = self.b3_1(x)  # 256
        x = self.b3_2(x)
        x = self.b3_3(x)  # 256
        x = self.b3_4(x)
        x = self.b3_5(x)  # 256
        x = self.b3_6(x)
        x = self.b3_7(x)

        # block4
        x = self.b4_1(x)  # 512
        x = self.b4_2(x)
        x = self.b4_3(x)  # 512
        x = self.b4_4(x)
        x = self.b4_5(x)  # 512
        x = self.b4_6(x)
        block4 = x
        x = self.b4_7(x)

        # block5
        x = self.b5_1(x)  # 512
        x = self.b5_2(x)
        x = self.b5_3(x)  # 512
        x = self.b5_4(x)
        x = self.b5_5(x)  # 512
        x = self.b5_6(x)
        x = self.b5_7(x)

        return block4, x


def vgg16():
    return VGG16()
