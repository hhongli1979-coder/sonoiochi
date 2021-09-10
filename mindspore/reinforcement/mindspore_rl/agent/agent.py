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
Implementation of Agent base class.
"""

import mindspore.nn as nn


class Agent(nn.Cell):
    """
    The base class for the Agent.
    """

    def __init__(self, num_actor, actors, learner):
        super(Agent, self).__init__(auto_prefix=False)
        self._actors = actors
        self._num_actor = num_actor
        self._learner = learner

    def init(self):
        """
        Initialize the agent.
        """

        self.reset_all()

    def reset_all(self):
        """
        Reset the agent
        """

        state, done = self._actors.reset()
        return state, done

    def act(self):
        """
        The act function interface.
        """

        raise NotImplementedError("Method should be overriden by subclass.")

    def learn(self, samples):
        """
        The learn functoin interface.

        Args:
            samples (Tensor): the sample from replay buffer.
        """

        raise NotImplementedError("Method should be overriden by subclass.")

    def update(self):
        """
        The update function interface
        """

        raise NotImplementedError("Method should be overriden by subclass.")

    def env_setter(self, env):
        """
        Set the agent environment.

        Args:
            env (object): the input environment.
        """
        self._actors.env_setter(env)

    @property
    def actors(self):
        """
        Get the actors of the agent.

        Returns:
            actors.
        """
        return self._actors

    @property
    def num_actor(self):
        """
        Get the number of the actors of the agent.

        Returns:
            num_actor (int), actor numbers.
        """
        return self._num_actor

    @property
    def learner(self):
        """
        Get the learner of the agent.

        Returns:
            learner.
        """
        return self._learner
