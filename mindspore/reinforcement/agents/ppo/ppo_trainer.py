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

from agents.core.trainer import Trainer
import matplotlib.pyplot as plt
import numpy as np
import mindspore as ms
from mindspore.common.api import ms_function
from mindspore.common.parameter import Parameter
from mindspore import Tensor
from mindspore.ops import operations as P
import mindspore.nn as nn
import mindspore.numpy as msnp

class PPOTrainer(Trainer):
    def __init__(self,
                 agent,
                 env):
        nn.Cell.__init__(self, auto_prefix=False)
        self._agent = agent
        self._env = env
        self.all_ep_r = []
        self._total_reward = Parameter(Tensor(0, ms.float32), name='reward', requires_grad=False)
        self.j = Parameter(Tensor(1, ms.float32), name='duration_j', requires_grad=False)
        self.zero = Parameter(Tensor(0, ms.float32))
        self.one = Parameter(Tensor(1, ms.float32))
        self.assign = P.Assign()
        self.squeeze = P.Squeeze()
        self.mod = P.Mod()
        self.equal = P.Equal()
        self.less = P.Less()
        super(PPOTrainer, self).__init__(env, agent)

    def train(self, episode, batchsize, duration):
        state, done = self._agent.update_and_reset()
        for i in range(episode):
            total_reward = self.train_one_episode(batchsize, duration)
            if i == 0:
                self.all_ep_r.append(total_reward.asnumpy())
            else:
                self.all_ep_r.append(total_reward.asnumpy() * 0.1 + self.all_ep_r[-1]*0.9)
            print("Episode {}, Total reward is {}".format(i, total_reward.asnumpy()))
            self.assign(self._total_reward, self.zero)
            self._total_reward.asnumpy()
        plt.plot(np.arange(len(self.all_ep_r)), self.all_ep_r)
        plt.xlabel('Episode')
        plt.ylabel('Moving averaged episode reward')
        plt.show()

    def train_one_episode(self, batchsize, duration):
        state, _ = self._agent.reset_agent()
        while(self.less(self.j, duration+1)):
            _, r, state = self._agent.act(state)
            if self.equal(self.mod((self.j), batchsize), 0) or self.equal(self.j, duration):
                self._agent.update()

                state_list = self._buffer.buffer[0]
                action_list = self._buffer.buffer[1]
                reward_list = self._buffer.buffer[2]
                next_state_list = self._buffer.buffer[3]

                self._agent.learn(state_list, action_list, reward_list, next_state_list)
                self._buffer.reset()
            self.j += 1
            r = self.squeeze(r)
            self._total_reward += r
        self.assign(self.j, self.one)
        return self._total_reward



