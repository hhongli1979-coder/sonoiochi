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

"""models init"""
from . import (
    inceptionv3,
    layers,
    mobilenetv3,
    model_factory,
    registry,
    resnet,
    vit,
)
from .helpers import *
from .inceptionv3 import *
from .layers import *
from .mobilenetv3 import *
from .model_factory import *
from .registry import *
from .resnet import *
from .vit import *

# some net module is replaced by the net function with the same name when we do from .net import *
# we cannot use net.__all__, so we manually copy net.__all__ here.
__all__ = []
__all__.extend(["InceptionV3", "inception_v3"])
__all__.extend(layers.__all__)
__all__.extend(mobilenetv3.__all__)
__all__.extend(model_factory.__all__)
__all__.extend(registry.__all__)
__all__.extend(resnet.__all__)
__all__.extend(vit.__all__)
