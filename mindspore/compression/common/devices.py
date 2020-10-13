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
"""Device define"""
import enum
import typing
import mindspore.nn as nn
from .constant import Types

__all__ = ["Devices"]


class TargetSpec:
    """
    A class for different backends. Default support types is int8
    Args:
        support_ops: the ops supported by the backend, e.g. ConvSparse, ConvQuant, etc.
        support_types: only use for quantization, for example: INT4, INT8, FP16, etc.
        allow_mix_precision: only use for quantization
        sparse_ops: supported sparse ops, right now use default Conv2d and Dense
    """
    def __init__(self,
                 support_ops: typing.Tuple = None,
                 support_types: typing.Tuple = None,
                 allow_mix_precision: bool = False,
                 sparse_ops: typing.Tuple = None):
        if support_ops is None:
            support_ops = []
        self.support_ops = support_ops

        if support_types is None:
            support_types = [Types.INT8]

        self.support_types = support_types
        self.allow_mix_precision = allow_mix_precision
        self.sparse_ops = sparse_ops

    @property
    def allow_sparsity(self):
        return len(self.sparse_ops) > 0


class Devices(enum.Enum):
    """
    A enum devices supported
    """
    ASCEND310 = TargetSpec(None, (Types.INT8, Types.FLOAT16), True, (nn.Conv2d, nn.Dense, nn.BatchNorm2d))
    ASCEND910 = TargetSpec(None, (Types.INT8, Types.FLOAT16), True, (nn.Conv2d, nn.Dense, nn.BatchNorm2d))
    GPU = TargetSpec(None, (Types.INT8, Types.FLOAT16), True, (nn.Conv2d, nn.Dense, nn.BatchNorm2d))
    ARM = TargetSpec(None, (Types.INT8, Types.FLOAT16), True, (nn.Conv2d, nn.Dense, nn.BatchNorm2d))
    NPU = TargetSpec(None, (Types.INT8, Types.FLOAT16), True, (nn.Conv2d, nn.Dense, nn.BatchNorm2d))
