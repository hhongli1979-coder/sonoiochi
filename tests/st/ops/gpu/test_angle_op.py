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

import tensorflow as tf
import numpy as np
from mindspore.ops import operations as op
from mindspore.nn import Cell
from mindspore.common.tensor import Tensor
from ...utils import allclose_nparray
from ...meta import OpsFactory
from ...grad import GradOfFirstInput
from mindspore.common import dtype_to_nptype
from mindspore import log as logger

tf.config.experimental.set_visible_devices([], 'GPU')
tf.compat.v1.disable_eager_execution()

