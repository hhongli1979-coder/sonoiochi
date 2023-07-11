# Copyright 2023 Huawei Technologies Co., Ltd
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
"""Hypercomplex Convolution-BatchNorm Implementation"""
from typing import Tuple
from mindspore.common.tensor import Tensor
from mindspore import ops as P, numpy as np
from mindspore.nn.cell import Cell


class _ConvBnImpl:

    def update_fused_conv_weights(self, cbn: Cell) -> None:
        pass


class _BaseConvBnImpl(_ConvBnImpl):
    """Base Convolution - Batch Normalization class"""
    rsqrt: P.Primitive = P.Rsqrt()

    @staticmethod
    def _broadcast(t: Tensor, sh: Tuple[int]) -> Tensor:
        while len(t.shape) < len(sh):
            t = P.expand_dims(t, -1)
        t = P.broadcast_to(t, sh)
        return t

    def update_fused_conv_weights(self, cbn: Cell) -> None:
        gamma = _BaseConvBnImpl.rsqrt(cbn.bn.moving_sigma2 + cbn.bn.eps)
        gamma_x = cbn.bn.bn_impl.scale_x * gamma
        gamma_y = cbn.bn.bn_impl.scale_y * gamma
        gamma_x_bc = _BaseConvBnImpl._broadcast(gamma_x, cbn.conv.conv_impl.weight_x.shape)
        gamma_y_bc = _BaseConvBnImpl._broadcast(gamma_y, cbn.conv.conv_impl.weight_y.shape)
        zero_bias = np.zeros_like(cbn.conv.conv_impl.weight_x)
        cbn.fused_weight_x, cbn.fused_weight_y = cbn.bn.bn_impl.scale_and_shift(
            cbn.conv.conv_impl.weight_x,
            cbn.conv.conv_impl.weight_y,
            gamma_x_bc,
            gamma_y_bc,
            zero_bias,
            zero_bias
        )
        b_x = P.neg(cbn.bn.moving_mean_x)
        b_y = P.neg(cbn.bn.moving_mean_y)
        if cbn.has_bias:
            b_x += cbn.conv.bias_x
            b_y += cbn.conv.bias_y
        cbn.fused_bias_x, cbn.fused_bias_y = cbn.bn.bn_impl.scale_and_shift(
            b_x,
            b_y,
            gamma_x,
            gamma_y,
            cbn.bn.bn_impl.shift_x,
            cbn.bn.bn_impl.shift_y
        )
