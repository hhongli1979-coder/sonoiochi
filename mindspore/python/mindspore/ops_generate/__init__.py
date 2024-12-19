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

"""
Primitive operator classes and operator functional.

A collection of operators to build neural networks or to compute functions.
"""

from mindspore.ops_generate import (arg_dtype_cast, arg_handler)
from mindspore.ops_generate import utils

from mindspore.ops_generate.arg_dtype_cast import *
from mindspore.ops_generate.arg_handler import *


from mindspore.ops_generate.utils.gen_utils import safe_load_yaml

__all__ = []
__all__.extend(utils.__all__)
__all__.extend(arg_dtype_cast.__all__)
__all__.extend(arg_handler.__all__)
