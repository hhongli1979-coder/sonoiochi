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
import mindspore
import mindspore.nn as nn
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from src.config import yolact_plus_resnet50_config as cfg
import mindspore.ops as ops
# from .mobilenet_v1 import conv_bn_relu, MobileNetV1
# from .resnet import resnet50


class ResNetV1Fpn(nn.Cell):
    """
    Implements a general version of the FPN introduced in
    https://arxiv.org/pdf/1612.03144.pdf

    Parameters (in cfg.fpn):
        - num_features (int): The number of output features in the fpn layers.
        - interpolation_mode (str): The mode to pass to F.interpolate.
        - num_downsample (int): The number of downsampled layers to add onto the selected layers.
                                These extra layers are downsampled from the last selected layer.

    Args:
        - in_channels (list): For each conv layer you supply in the forward pass,
                              how many features will it have?
    """
    __constants__ = ['interpolation_mode', 'num_downsample', 'use_conv_downsample', 'relu_pred_layers',
                     'lat_layers', 'pred_layers', 'downsample_layers', 'relu_downsample_layers']

    def __init__(self, in_channels):
        # [src_channels[i] for i in self.selected_layers]
        # in_channels list:512,1024,2048
        super().__init__()
        self.zeros = ops.Zeros()
        self.resize_bilinear = nn.ResizeBilinear()
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=1, stride=2)
        self.lat_layers = nn.CellList([
            nn.Conv2d(x, 256, kernel_size=1)
            for x in reversed(in_channels)
        ])

        # This is here for backwards compatability
        self.pred_layers = nn.CellList([
            nn.Conv2d(256, 256, kernel_size=3, pad_mode='same')
            for _ in in_channels
        ])

        if cfg['fpn']['use_conv_downsample']:
            self.downsample_layers = nn.CellList([
                nn.Conv2d(256, 256, kernel_size=3, pad_mode='same', stride=2)
                for _ in range(2)
            ])

        self.interpolation_mode = cfg['fpn']['interpolation_mode']
        # self.num_downsample = cfg['fpn']['num_downsample']
        self.num_downsample = 1
        self.use_conv_downsample = cfg['fpn']['use_conv_downsample']
        self.relu_downsample_layers = cfg['fpn']['relu_downsample_layers']
        self.relu_pred_layers = cfg['fpn']['relu_pred_layers']

    def construct(self, convouts):
        """
        Args:
            - convouts (list): A list of convouts for the corresponding layers in in_channels.
        Returns:
            - A list of FPN convouts in the same order as x with extra downsample layers if requested.
        """
        input = []
        input.append(convouts[1])
        input.append(convouts[2])
        input.append(convouts[3])
        out = []
        x = self.zeros((1), mindspore.float32)
        # for i in range(len(convouts)):
        for i in range(3) :
            out.append(x)

        # For backward compatability, the conv layers are stored in reverse but the input and output is
        # given in the correct order. Thus, use j=-i-1 for the input and output and i for the conv layers.
        # j = len(convouts) # j = 4      j=3的时候不用上/下采样   2  1
        j = 3
        for lat_layer in self.lat_layers:
            j -= 1

            # if j < len(convouts) - 1:
            if j < 2:    # 2 false 1 0    input[1].shape input[0].shape
                _, _, h, w = input[j].shape
                x = self.resize_bilinear(x, size=(h, w))
            _x = lat_layer(input[j])
            x = x + _x
            out[j] = x

        # This janky second loop is here because TorchScript.
        # j = len(convouts)
        j = 3
        for pred_layer in self.pred_layers:
            j -= 1
            out[j] = pred_layer(out[j])

            if self.relu_pred_layers:
                out[j] = self.relu(out[j])

        cur_idx = len(out)

        # In the original paper, this takes care of P6
        if self.use_conv_downsample:
            for downsample_layer in self.downsample_layers:
                out.append(downsample_layer(out[-1]))
        else:
            for idx in range(self.num_downsample):
                # Note: this is an untested alternative to out.append(out[-1][:, :, ::2, ::2]). Thanks TorchScript.
                out.append(self.pool(out[-1]))

        if self.relu_downsample_layers:
            for idx in range(len(out) - cur_idx):
                out[idx] = self.relu(out[idx + cur_idx])

        return out