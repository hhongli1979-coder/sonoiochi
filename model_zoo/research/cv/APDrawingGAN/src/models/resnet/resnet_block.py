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
import mindspore.nn as nn

from src.models.common import ReflectionPad2d, ReplicationPad2d


# Define a resnet block
class ResnetBlock(nn.Cell):
    def __init__(self, dim, padding_type, norm_layer, use_dropout, use_bias):
        super(ResnetBlock, self).__init__()
        self.conv_block = self.build_conv_block(dim, padding_type, norm_layer,
                                                use_dropout, use_bias)

    def build_conv_block(self, dim, padding_type, norm_layer, use_dropout,
                         use_bias):
        conv_block = []
        p = 0
        if padding_type == 'reflect':
            conv_block += [ReflectionPad2d(((1, 1), (1, 1)))]
        elif padding_type == 'replicate':
            conv_block += [ReplicationPad2d(((1, 1), (1, 1)))]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' %
                                      padding_type)

        conv_block += [
            nn.Conv2d(dim,
                      dim,
                      kernel_size=3,
                      padding=p,
                      pad_mode='pad',
                      has_bias=use_bias),
            norm_layer(dim),
            nn.ReLU()
        ]
        if use_dropout:
            conv_block += [nn.Dropout(0.5)]

        p = 0
        if padding_type == 'reflect':
            conv_block += [ReflectionPad2d(((1, 1), (1, 1)))]
        elif padding_type == 'replicate':
            conv_block += [ReplicationPad2d(((1, 1), (1, 1)))]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' %
                                      padding_type)
        conv_block += [
            nn.Conv2d(dim,
                      dim,
                      kernel_size=3,
                      padding=p,
                      pad_mode='pad',
                      has_bias=use_bias),
            norm_layer(dim)
        ]

        return nn.SequentialCell(*conv_block)

    def construct(self, x):
        out = x + self.conv_block(x)
        return out
