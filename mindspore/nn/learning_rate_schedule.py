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
"""Learning rate schedule."""

import numpy as np

from ..common.tensor import Tensor
from ..common.parameter import Parameter
from ..common import dtype as mstype
from ..ops import operations as P
from .cell import Cell


class LearningRateSchedule(Cell):
    def __init__(self):
        super(LearningRateSchedule, self).__init__()

    def construct(self, global_step):
        raise NotImplementedError


class PolynomialDecayLearningRate(LearningRateSchedule):
    def __init__(self, start_learning_rate, end_learning_rate, decay_steps, power):
        super(PolynomialDecayLearningRate, self).__init__()
        self.decay_steps = Tensor(np.array([decay_steps]).astype(np.float32))
        self.start_learning_rate = Tensor(np.array([start_learning_rate]).astype(np.float32))
        self.end_learning_rate = Tensor(np.array([end_learning_rate]).astype(np.float32))
        self.diff_learning_rate = Tensor(np.array([start_learning_rate - end_learning_rate]).astype(np.float32))
        self.power = power
        self.one = Tensor(np.array([1.0]).astype(np.float32))
        self.min = P.Minimum()
        self.pow = P.Pow()

    def construct(self, global_step):
        step = self.min(global_step, self.decay_steps)
        p = step / self.decay_steps
        lr = self.diff_learning_rate * self.pow(self.one - p, self.power) + self.end_learning_rate
        return lr


class WarmpUpLearningRate(LearningRateSchedule):
    def __init__(self, learning_rate, warmup_steps):
        super(WarmpUpLearningRate, self).__init__()
        self.warmup_steps = Tensor(np.array([warmup_steps]).astype(np.float32))
        self.learning_rate = Tensor(np.array([learning_rate]).astype(np.float32))
        self.min = P.Minimum()
        # TODO: check warmup steps > 0

    def construct(self, global_step):
        warmup_percent = self.min(global_step, self.warmup_steps)/ self.warmup_steps
        return self.learning_rate * warmup_percent
