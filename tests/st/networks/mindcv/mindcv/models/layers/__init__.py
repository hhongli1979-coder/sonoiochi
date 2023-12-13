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

# For more details, please refer to MindCV (https://github.com/mindspore-lab/mindcv)

"""layers init"""
from . import (
    compatibility,
    drop_path,
    format,
    patch_dropout,
    pooling,
    pos_embed,
    squeeze_excite,
)
from .compatibility import *
from .drop_path import *
from .format import *
from .patch_dropout import *
from .pooling import *
from .pos_embed import *
from .squeeze_excite import *

__all__ = []
__all__.extend(compatibility.__all__)
