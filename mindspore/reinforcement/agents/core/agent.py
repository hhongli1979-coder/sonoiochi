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

import mindspore.nn as nn

class Agent(nn.Cell):
    def __init__(self, num_actor, actors, learner):
        super(Agent, self).__init__(auto_prefix=False)
        self._actors = actors
        self._num_actor = num_actor
        self._learner = learner

    def init(self, buffer, env):
        self.reset_all()

    def reset_all(self):
        # temp = [actor.reset() for actor in self._actors]
        state, done = self._actors.reset()
        return state, done

    def act(self, buffer, policy, idx):
        pass

    def learn(self, samples):
        pass

    def update(self, idx):
        pass

    def env_setter(self, env):
        # for actor in self._actors:
        #     actor.env_setter(env)
        self._actors.env_setter(env)

    @property
    def actors(self):
        return self._actors

    @property
    def num_actor(self):
        return self._num_actor

    @property
    def learner(self):
        return self._learner
