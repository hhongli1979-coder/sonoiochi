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
"""
Implementation of Actor base class
"""

import mindspore as ms
from mindspore import Tensor
import mindspore.nn as nn
import numpy as np


class Actor(nn.Cell):
    """
    Base class for all actors.
    """

    def __init__(self):
        super(Actor, self).__init__(auto_prefix=False)
        self._environment = None
        self._eval_env = None
        self.false = Tensor(np.array([False,]), ms.bool_)

    def act(self, state):
        """
        The interface of the act function.
        User will need to overload this function according to
        the algorithm. But argument of this function should be
        the state output from the environment.

        Args:
            state (Tensor): the output state from the environment.

        Returns:
            - done (Tensor), whether the simulation is finish or not.
            - reward (Tensor), simulation reward
            - state (Tensor), simulation state
        """

        raise NotImplementedError("Method should be overriden by subclass.")

    def act_init(self, state):
        """
        The interface of the act initialization function.
        User will need to overload this function according to
        the algorithm. But argument of this function should be
        the state output from the environment.

        Args:
            state (Tensor): the output state from the environment.

        Returns:
            - done (Tensor), whether the simulation is finish or not.
            - reward (Tensor), simulation reward
            - state (Tensor), simulation state
        """

        raise NotImplementedError("Method should be overriden by subclass.")

    def evaluate(self, state):
        """
        The interface of the act evaluation function.
        User will need to overload this function according to
        the algorithm. But argument of this function should be
        the state output from the environment.

        Args:
            state (Tensor): the output state from the environment.

        Returns:
            - done (Tensor), whether the simulation is finish or not.
            - reward (Tensor), simulation reward
            - state (Tensor), simulation state
        """

        raise NotImplementedError("Method should be overriden by subclass.")

    def update(self):
        """
        The interface of the update function.
        User will need to overload this function according to
        the algorithm.
        Args:
            tau(float): add a factor `tau` to update weight.
        """

        raise NotImplementedError("Method should be overriden by subclass.")

    def env_setter(self, env):
        """
        Set the environment.

        Args:
            env (object): the input environment.

        Returns:
            environment.
        """

        self._environment = env
        return self._environment

    def reset_collect_actor(self):
        """
        Reset the collect actor.

        Returns:
            state, the state of the actor after reset.
        """

        state = self._environment.reset()
        return state, self.false

    def reset_eval_actor(self):
        """
        Reset the eval actor.

            Return:
                state, the state of the actor after reset.
        """

        state = self._eval_env.reset()
        return state, self.false

    @property
    def steps(self):
        """
        Get the number of the steps.

        Returns:
            The number of steps.
        """

        return self._step
