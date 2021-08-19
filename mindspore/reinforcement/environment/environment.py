# Copyright 2021 Huawei Technologies Co., Ltd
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

import gym
import random
from mindspore.ops import operations as P
import mindspore as ms
import numpy as np
from mindspore import Tensor
from mindspore.common.api import ms_function
from mindspore.common.parameter import Parameter, ParameterTuple
from mindspore.ops.operations import inner_ops as inner
import mindspore.nn as nn
from gym import spaces

class Environment(nn.Cell):
    def __init__(self,
                 params):
        super(Environment, self).__init__(auto_prefix=False)
        self.params = params
        self._name = params['name']
        self._env = gym.make(self._name)
        self._done = False

        np_to_ms_dtype_output = {
            np.dtype(np.float32): ms.float32,
            np.dtype(np.float64): ms.float64,
            np.dtype(np.int64): ms.int64,
            np.dtype(np.int32): ms.int32
        }

        np_to_ms_dtype_input = {
            np.dtype(np.float32): ms.float32,
            np.dtype(np.float64): ms.float32,
            np.dtype(np.int64): ms.int32,
            np.dtype(np.int32): ms.int32
        }

        pyfunc_state_shape = self._env.observation_space.shape
        pyfunc_action_shape = self._env.action_space.shape

        self._pyfunc_state_dtype = self._env.observation_space.dtype
        self._pyfunc_action_dtype = self._env.action_space.dtype

        self._state_space_dim = pyfunc_state_shape[0]
        action_space = self._env.action_space
        if isinstance(action_space, spaces.Discrete):
            self._action_space_dim = action_space.n
        elif isinstance(action_space, spaces.Box):
            self._action_space_dim = action_space.shape[0]

        self.step_ops = P.PyFunc(self._step, [np_to_ms_dtype_input[self._pyfunc_action_dtype], ], [pyfunc_action_shape, ],
                                 [np_to_ms_dtype_output[self._pyfunc_state_dtype], ms.float32, ms.bool_], [pyfunc_state_shape, (1,), (1,)])
        self.reset_ops = P.PyFunc(self._reset, [], [],
                                  [np_to_ms_dtype_output[self._pyfunc_state_dtype], ], [pyfunc_state_shape, ])

    def reset(self):
        return self.reset_ops()[0]

    def step(self, action):
        return self.step_ops(action)

    def clone(self):
        env = Environment(self.params)
        return env

    @property
    def done(self):
        return self._done

    @property
    def state_space_dim(self):
        return self._state_space_dim

    @property
    def action_space_dim(self):
        return self._action_space_dim

    def _reset(self):
        self._done = False
        s0 = self._env.reset()
        s0 = s0.astype(np.float32)
        return s0

    def _step(self, action):
        s1, r1, done, _ = self._env.step(action)
        s1 = s1.astype(self._pyfunc_state_dtype)
        r1 = np.array([r1]).astype(np.float32)
        done = np.array([done])
        return s1, r1, done
