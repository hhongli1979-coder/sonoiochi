# Copyright 2021 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Basic Module for Semantic Segmentation"""

from collections import OrderedDict
import mindspore.nn as nn


__all__ = ['_ConvBNReLU', 'InvertedResidual', 'SeparableConv2d']

class SeparableConv2d(nn.Cell):
    '''SeparableConv2d'''
    def __init__(self, inplanes, planes, kernel_size=3, stride=1, dilation=1, relu_first=True, bias=False):
        super().__init__()
        depthwise = nn.Conv2d(inplanes, inplanes, kernel_size,
                              stride=stride, pad_mode='pad', padding=dilation,
                              dilation=dilation, group=inplanes, has_bias=bias)
        bn_depth = nn.BatchNorm2d(inplanes)
        pointwise = nn.Conv2d(inplanes, planes, 1, has_bias=bias)
        bn_point = nn.BatchNorm2d(planes)
        relu = nn.ReLU()

        if relu_first:
            self.block = nn.SequentialCell(OrderedDict([('relu', relu),
                                                        ('depthwise', depthwise),
                                                        ('bn_depth', bn_depth),
                                                        ('pointwise', pointwise),
                                                        ('bn_point', bn_point)]))
        else:
            self.block = nn.SequentialCell(OrderedDict([('depthwise', depthwise),
                                                        ('bn_depth', bn_depth),
                                                        ('relu1', relu),
                                                        ('pointwise', pointwise),
                                                        ('bn_point', bn_point),
                                                        ('relu2', relu)]))

    def construct(self, x):
        return self.block(x)

class _ConvBNReLU(nn.Cell):
    '''_ConvBNReLU'''
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, \
                       dilation=1, groups=1, relu6=False):
        super(_ConvBNReLU, self).__init__()
        if padding > 0:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, "pad", \
                                  padding, dilation, groups, has_bias=False)
        else:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, "valid", \
                                  padding, dilation, groups, has_bias=False)

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6() if relu6 else nn.ReLU()

    def construct(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

# -----------------------------------------------------------------
#                      For MobileNetV2
# -----------------------------------------------------------------
class InvertedResidual(nn.Cell):
    '''InvertedResidual'''
    def __init__(self, in_channels, out_channels, stride, expand_ratio, dilation=1):
        super(InvertedResidual, self).__init__()
        assert stride in [1, 2]
        self.use_res_connect = stride == 1 and in_channels == out_channels
        inter_channels = int(round(in_channels * expand_ratio))
        layers = []

        if expand_ratio != 1:
            # pw
            layers.append(_ConvBNReLU(in_channels, inter_channels, 1, relu6=True))

        layers.extend([
            # dw
            _ConvBNReLU(inter_channels, inter_channels, 3, stride, dilation, dilation, \
                        groups=inter_channels, relu6=True),
            # pw-linear
            nn.Conv2d(inter_channels, out_channels, 1, has_bias=False),
            nn.BatchNorm2d(out_channels)])

        self.conv = nn.SequentialCell(layers)

    def construct(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)
