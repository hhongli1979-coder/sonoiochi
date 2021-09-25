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
""" Common Cells """
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore.ops import constexpr


class InstanceNorm2d(nn.GroupNorm):
    """ Rewrite of original GroupNorm """
    def __init__(self,
                 num_groups,
                 num_channels,
                 eps=1e-05,
                 affine=True,
                 gamma_init='ones',
                 beta_init='zeros'):
        super().__init__(num_groups,
                         num_channels,
                         eps=1e-05,
                         affine=True,
                         gamma_init='ones',
                         beta_init='zeros')
        self.pow = ops.Pow()

    def _cal_output(self, x):
        """calculate groupnorm output"""
        batch, channel, height, width = self.shape(x)
        _channel_check(channel, self.num_channels)
        x = self.reshape(x, (batch, self.num_groups, -1))
        mean = self.reduce_mean(x, 2)
        var = self.reduce_sum(self.square(x - mean),
                              2) / (channel * height * width / self.num_groups)
        std = self.pow((var + self.eps), 0.5)
        x = (x - mean) / std
        x = self.reshape(x, (batch, channel, height, width))
        output = x * self.reshape(self.gamma, (-1, 1, 1)) + self.reshape(
            self.beta, (-1, 1, 1))
        return output


@constexpr
def _channel_check(channel, num_channel):
    if channel != num_channel:
        raise ValueError("the input channel is not equal with num_channel")


class ReflectionPad2d(nn.Pad):
    def __init__(self, paddings):
        super().__init__(paddings, mode="REFLECT")


class ReplicationPad2d(nn.Pad):
    def __init__(self, paddings):
        super().__init__(paddings, mode="SYMMETRIC")


class ConstantPad2d(nn.Pad):
    def __init__(self, paddings):
        super().__init__(paddings, mode="CONSTANT")
