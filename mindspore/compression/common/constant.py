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
"""Constant module for Espresso"""
import enum
import re
from types import DynamicClassAttribute


__all__ = ["Types", "QuantScheme", "OptimizeOption", "PruneScheme"]


@enum.unique
class Types(enum.Enum):
    """
    For type switch
    """
    INT1 = "INT1"
    INT2 = "INT2"
    INT3 = "INT3"
    INT4 = "INT4"
    INT5 = "INT5"
    INT6 = "INT6"
    INT7 = "INT7"
    INT8 = "INT8"

    UINT1 = "UINT1"
    UINT2 = "UINT2"
    UINT3 = "UINT3"
    UINT4 = "UINT4"
    UINT5 = "UINT5"
    UINT6 = "UINT6"
    UINT7 = "UINT7"
    UINT8 = "UINT8"

    FLOAT16 = "FLOAT16"
    FLOAT32 = "FLOAT32"

    def __str__(self):
        return f"{self.name}"

    @staticmethod
    def is_signed(dtype):
        return dtype in [Types.INT2, Types.INT3, Types.INT4, Types.INT5, Types.INT6, Types.INT7, Types.INT8]

    @staticmethod
    def switch_signed(dtype):
        """switch signed"""
        type_map = {
            Types.INT2: Types.UINT2,
            Types.INT3: Types.UINT3,
            Types.INT4: Types.UINT4,
            Types.INT5: Types.UINT5,
            Types.INT6: Types.UINT6,
            Types.INT7: Types.UINT7,
            Types.INT8: Types.UINT8,
            Types.UINT2: Types.INT2,
            Types.UINT3: Types.INT3,
            Types.UINT4: Types.INT4,
            Types.UINT5: Types.INT5,
            Types.UINT6: Types.INT6,
            Types.UINT7: Types.INT7,
            Types.UINT8: Types.INT8
        }

        return type_map[dtype]

    @DynamicClassAttribute
    def value(self):
        """The value of the Enum member."""
        return int(re.search(r"(\d+)", self._value_).group(1))


class QuantScheme(enum.Enum):
    """
    An enum for quant scheme.
    """
    PER_CHANNEL_AFFINE = 0
    PER_CHANNEL_SYMMETRIC = 1
    PER_LAYER_AFFINE = 2
    PER_LAYER_SYMMETRIC = 3

    def __str__(self):
        return self.value

    @staticmethod
    def decide_quant_scheme(*, per_channel: bool, symmetric: bool):
        qscheme_map = {
            (True, True): QuantScheme.PER_CHANNEL_SYMMETRIC,
            (True, False): QuantScheme.PER_CHANNEL_AFFINE,
            (False, True): QuantScheme.PER_LAYER_SYMMETRIC,
            (False, False): QuantScheme.PER_LAYER_AFFINE
        }
        return qscheme_map[(per_channel, symmetric)]

    @staticmethod
    def decode_quant_scheme(quant_scheme):
        decode_map = {
            QuantScheme.PER_CHANNEL_AFFINE: (True, False),
            QuantScheme.PER_CHANNEL_SYMMETRIC: (True, True),
            QuantScheme.PER_LAYER_AFFINE: (False, False),
            QuantScheme.PER_LAYER_SYMMETRIC: (False, True)
        }
        return decode_map[quant_scheme]


class PruneScheme(enum.Enum):
    """
    An enum for prune scheme.
    """
    # apply sparsity to weight
    WEIGHT_SPARSITY = 0

    # apply sparsity to channel, and then use structure to prune channel
    CHANNEL_SPARSITY = 1

    # apply block sparsity, this mode may need some backend support information, like the block size etc.
    BLOCK_SPARSITY = 2

    def __str__(self):
        return self.name


class OptimizeOption(enum.Enum):
    """
    An enum for the model optimize option
    """
    # default optimization method
    #
    # converter will optimize for the best latency, size and precision according to the
    # information provided to the converter.
    DEFAULT = "DEFAULT"

    # converter will optimize for the best latency, e.g. using all int8 for activation and weight,
    # using structure pruning other than sparse pruning
    # need to pass the calibration dataset/iterator to the quantizer
    LATENCY_FIRST = "LATENCY_FIRST"

    # converter will optimize for the best model size, e.g. using sparse
    # converter will just quantize the weight of the model, other than the activation, which
    # means you don't need to provide a calibration dataset
    SIZE_FIRST = "SIZE_FIRST"

    # if the precision is much important other than the speed, in this mode, we provide a precision
    # first quantization, you need to provide a validation dataset to for automatically use to find
    # strategy to quantization
    AUTO = "AUTO"

    def __str__(self):
        return self.value
