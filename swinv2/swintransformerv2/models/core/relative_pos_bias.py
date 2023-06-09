# Copyright 2022 Huawei Technologies Co., Ltd
# Copyright 2022 Aerospace Information Research Institute,
# Chinese Academy of Sciences.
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
"""relative pos bias of swintransformerv2"""
import numpy as np

from mindspore import nn
from mindspore.common.tensor import Tensor
from mindspore.common.parameter import Parameter
import mindspore.common.initializer as weight_init
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P

from swintransformerv2.models.layers.layers import Linear


class RelativePositionBias(nn.Cell):
    """relative position bias"""
    def __init__(self, window_size, num_heads):
        super(RelativePositionBias, self).__init__()

        self.window_size = window_size
        # cls to token & token to cls & cls to cls
        self.num_relative_distance = (2 * window_size[0] - 1) * (2 * window_size[1] - 1) + 3

        self.relative_position_bias_table = Parameter(
            weight_init.initializer(
                weight_init.TruncatedNormal(sigma=.02),
                (self.num_relative_distance, num_heads)),
            name='relative_position_bias_table')

        # get pair-wise relative position index for each token inside the window
        coords_h = Tensor(np.arange(window_size[0]), mstype.int32)
        coords_w = Tensor(np.arange(window_size[1]), mstype.int32)
        coords = P.Stack(axis=0)(P.Meshgrid(indexing='ij')((coords_h, coords_w)))  # 2, Wh, Ww
        coords_flatten = P.Flatten()(coords)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = P.Transpose()(relative_coords, (1, 2, 0)).asnumpy()  # Wh*Ww, Wh*Ww, 2

        relative_coords[:, :, 0] += window_size[0] - 1
        relative_coords[:, :, 1] += window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * window_size[1] - 1

        relative_position_index = \
            np.zeros(((window_size[0] * window_size[1] + 1),) * 2, dtype=int)

        relative_position_index[1:, 1:] = np.sum(relative_coords, axis=-1)  # Wh*Ww, Wh*Ww
        relative_position_index[0, 0:] = self.num_relative_distance - 3
        relative_position_index[0:, 0] = self.num_relative_distance - 2
        relative_position_index[0, 0] = self.num_relative_distance - 1

        relative_position_index = Tensor(relative_position_index, mstype.int32)
        self.relative_position_index = Parameter(
            relative_position_index,
            requires_grad=False, name="relative_position_index")

        self.reshape = P.Reshape()
        self.transpose = P.Transpose()

        self.gather = P.Gather()

    def construct(self):
        relative_position_index = self.relative_position_index.view(-1)
        relative_position_bias = self.gather(self.relative_position_bias_table, relative_position_index, 0)
        relative_position_bias = self.reshape(
            relative_position_bias,
            (self.window_size[0] * self.window_size[1] + 1,
             self.window_size[0] * self.window_size[1] + 1, -1))
        relative_position_bias = self.transpose(relative_position_bias, (2, 0, 1))
        return relative_position_bias


class RelativePositionBiasForSwin(nn.Cell):
    """relative position bias for swin"""
    def __init__(self, window_size, num_heads):
        super(RelativePositionBiasForSwin, self).__init__()
        self.window_size = window_size
        # cls to token & token to cls & cls to cls
        self.num_relative_distance = (2 * window_size[0] - 1) * (2 * window_size[1] - 1)

        self.relative_position_bias_table = Parameter(
            weight_init.initializer(
                weight_init.TruncatedNormal(sigma=.02),
                (self.num_relative_distance, num_heads)),
            name='relative_position_bias_table')

        # get pair-wise relative position index for each token inside the window
        coords_h = Tensor(np.arange(window_size[0]), mstype.int32)
        coords_w = Tensor(np.arange(window_size[1]), mstype.int32)
        coords = P.Stack(axis=0)(P.Meshgrid(indexing='ij')((coords_h, coords_w)))  # 2, Wh, Ww
        coords_flatten = P.Flatten()(coords)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = P.Transpose()(relative_coords, (1, 2, 0)).asnumpy()  # Wh*Ww, Wh*Ww, 2

        relative_coords[:, :, 0] += window_size[0] - 1
        relative_coords[:, :, 1] += window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * window_size[1] - 1

        relative_position_index = Tensor(np.sum(relative_coords, axis=-1), mstype.int32)  # Wh*Ww, Wh*Ww
        self.relative_position_index = Parameter(
            relative_position_index, requires_grad=False, name="relative_position_index")

        self.reshape = P.Reshape()
        self.transpose = P.Transpose()
        self.expand_dim = P.ExpandDims()
        self.gather = P.Gather()

    def construct(self):
        relative_position_index = self.relative_position_index.view(-1)
        relative_position_bias = self.gather(self.relative_position_bias_table, relative_position_index, 0)
        relative_position_bias = self.reshape(
            relative_position_bias,
            (self.window_size[0] * self.window_size[1],
             self.window_size[0] * self.window_size[1], -1))
        relative_position_bias = self.transpose(relative_position_bias, (2, 0, 1))
        relative_position_bias = self.expand_dim(relative_position_bias, 0)
        return relative_position_bias


class LogSpacedCPB(nn.Cell):
    def __init__(self, window_size, num_heads, pretrained_window_size):
        super(LogSpacedCPB, self).__init__()
        self.window_size = window_size  # Wh, Ww
        # mlp to generate continuous relative position bias
        self.num_heads = num_heads
        self.cpb_mlp0 = Linear(2, 512, has_bias=True).to_float(mstype.float16)
        self.cpb_act1 =  nn.ReLU()
        self.cpb_mlp2 = Linear(512, num_heads, has_bias=False).to_float(mstype.float16)
        self.cast = P.Cast()
        
        # get relative_coords_table
        relative_coords_h = Tensor(np.arange(-(self.window_size[0] - 1), self.window_size[0]), mstype.float32)
        relative_coords_w = Tensor(np.arange(-(self.window_size[1] - 1), self.window_size[1]), mstype.float32)
        relative_coords_table = P.Stack(axis=0)(
            P.Meshgrid(indexing='ij')((relative_coords_h, relative_coords_w)))  # 1, 2*Wh-1, 2*Ww-1, 2
        relative_coords_table = P.Transpose()(relative_coords_table, (1, 2, 0))
        relative_coords_table = P.ExpandDims()(relative_coords_table, 0)
        if pretrained_window_size[0] > 0:
            relative_coords_table[:, :, :, 0] /= (pretrained_window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (pretrained_window_size[1] - 1)
        else:
            relative_coords_table[:, :, :, 0] /= (self.window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (self.window_size[1] - 1)
        relative_coords_table *= 8  # normalize to -8, 8
        sign = P.Sign()
        relative_coords_table = sign(relative_coords_table) * \
            Tensor(np.log2(np.abs(relative_coords_table.asnumpy()) + 1)) / np.log2(8)
        
        self.relative_coords_table = Parameter(
            Tensor(relative_coords_table, mstype.float16),
            requires_grad=False, name="relative_coords_table")
        
        # get pair-wise relative position index for each token inside the window
        coords_h = Tensor(np.arange(window_size[0]), mstype.int32)
        coords_w = Tensor(np.arange(window_size[1]), mstype.int32)
        coords = P.Stack(axis=0)(P.Meshgrid(indexing='ij')((coords_h, coords_w)))  # 2, Wh, Ww
        coords_flatten = P.Flatten()(coords)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = P.Transpose()(relative_coords, (1, 2, 0)).asnumpy()  # Wh*Ww, Wh*Ww, 2
        
        relative_coords[:, :, 0] += window_size[0] - 1      # shift to start from 0
        relative_coords[:, :, 1] += window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * window_size[1] - 1
        
        relative_position_index = np.sum(relative_coords, axis=-1)  # Wh*Ww, Wh*Ww
        
        self.relative_position_index = Parameter(
            Tensor(relative_position_index, mstype.int32),
            requires_grad=False, name="relative_position_index")
        
        self.reshape = P.Reshape()
        self.transpose = P.Transpose()
        self.expand_dim = P.ExpandDims()
        self.sigmoid = P.Sigmoid()

    def construct(self):
        x = self.cpb_mlp0(self.relative_coords_table)
        x = self.cpb_act1(x)
        x = self.cpb_mlp2(x)
        x = self.cast(x, mstype.float32)
        x = self.reshape(x, (-1, self.num_heads))
        relative_position_bias = x[self.reshape(self.relative_position_index, (-1,))]
        relative_position_bias = self.reshape(relative_position_bias, (
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1))
        # relative_position_bias = x[self.relative_position_index.view(-1)].view(
            # self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = self.transpose(relative_position_bias, (2, 0, 1))
        relative_position_bias = self.cast(relative_position_bias, mstype.float32)
        relative_position_bias = 16 * self.sigmoid(relative_position_bias)

        relative_position_bias = self.expand_dim(relative_position_bias, 0)
        return relative_position_bias
