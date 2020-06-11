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

"""string_ops"""

import numbers
from ..._checkparam import Validator as validator
from ..._checkparam import Rel
from ...common.dtype import tensor, dtype_to_pytype
from ...common import dtype as mstype
from ..primitive import prim_attr_register, PrimitiveWithInfer

class StringSplit(PrimitiveWithInfer):
    r"""
    Split elements of input based on delimiter into a SparseTensor.

    Args:
        skip_empty (bool): If True, skip the empty strings from the result.

    Inputs:
        - **input** (tuple[str]) - Strings to split.
        - **delimiter** (str) - Delimiter characters (bytes), or empty string.

    Outputs:
        - **indices** (Tensor) - A dense matrix of int64 representing the indices of the sparse tensor.
        - **values** (Tensor) - A vector of strings corresponding to the splited values.
        - **shape** (Tensor) - A length-2 vector of int64 representing the shape of the sparse tensor, where the first value is N and the second value is the maximum number of tokens in a single input entry.

    Examples:
        >>> input = ["hello word", "how are you"]
        >>> delimiter = " "
        >>> out = P.StringSplit(input, delimiter)
    """

    @prim_attr_register
    def __init__(self):
        pass

    def infer_shape(self, input, delimiter):
        return ([5, 2], [5], [2])

    def infer_dtype(self, input, delimiter):
        return (mstype.int64, mstype.uint8, mstype.int64)
