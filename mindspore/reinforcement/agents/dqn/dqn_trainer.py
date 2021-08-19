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
'''DQN Trainer'''
import time
import matplotlib.pyplot as plt

import mindspore as ms
import mindspore.nn as nn
import mindspore.numpy as msnp
from mindspore.common.parameter import Parameter
from mindspore.common.api import ms_function
from mindspore import Tensor
from mindspore.ops import operations as P
from agents.core.trainer import Trainer


class DQNTrainer(Trainer):
    '''DQN Trainer'''
    def __init__(self, msrl, params):
        nn.Cell.__init__(self, auto_prefix=False)
        self.zero = Tensor(0, ms.float32)
        self.eval_interval = 10
        self.assign = P.Assign()
        self.squeeze = P.Squeeze()
        self.less = P.Less()
        self.zero_value = Tensor(0, ms.float32)
        self.fill_value = Tensor(1000, ms.float32)
        self.mod = P.Mod()
        self.all_ep_r = []
        self.eval_interval = params['eval_interval']
        self.num_eval_episode = params['num_eval_episode']
        self.update_period = Tensor(10, ms.float32)
        super(DQNTrainer, self).__init__(msrl)

    def train(self, episode):
        '''Train DQN'''
        buffer_init_start = time.time()
        print("buffer init start...")
        self.fill_buffer()
        print("buffer init time: ", time.time() - buffer_init_start)

        for buffer in self.msrl.get_buffer().buffer:
            buffer.asnumpy()
        for i in range(episode):
            if i % self.eval_interval == 0:
                reward = self.evaluation()
                print("-----------------------------------------")
                print("Evaluation result in episode {} is {}".format(i, reward.asnumpy()))
                print("-----------------------------------------")
                self.all_ep_r.append(reward.asnumpy())
            episode_start = time.time()
            reward, steps = self.train_one_epo(self.update_period)
            episode_end = time.time()
            print("Total reward in episode ", i, "is ", reward.asnumpy())
            print("episode time: {}, steps: {}, average time: {}us".
                  format(episode_end - episode_start, steps.asnumpy(),
                         (episode_end - episode_start) * 1000 * 1000 / steps.asnumpy()))
        reward = self.evaluation()
        print("-----------------------------------------")
        print("Evaluation result in episode {} is {}".format(i, reward.asnumpy()))
        print("-----------------------------------------")
        self.all_ep_r.append(reward.asnumpy())
        self.plot(episode)

    def plot(self, episode):
        plt.plot(range(0, episode + 1, self.eval_interval), self.all_ep_r)
        plt.xlabel('Episode')
        plt.ylabel('Moving averaged episode reward')
        plt.show()
        plt.savefig("converge_graph_{}.png".format(episode))

    @ms_function
    def fill_buffer(self):
        state, done = self.msrl.agent_reset()
        i = self.zero_value
        while self.less(i, self.fill_value):
            done, _, state = self.msrl.agent_act_init(state)
            if done:
                state, done = self.msrl.agent_reset()
            i += 1
        return done

    @ms_function
    def train_one_epo(self, update_period=5):
        '''Train one episode'''
        state, done = self.msrl.agent_reset()
        total_reward = self.zero
        steps = self.zero
        while not done:
            done, r, state = self.msrl.agent_act_collect(state)
            r = self.squeeze(r)
            self.msrl.agent_learn(self.msrl.sample_buffer())
            total_reward += r
            steps += 1
            if not self.mod(steps, update_period):
                self.msrl.agent_update(self.tau)
        return total_reward, steps

    @ms_function
    def evaluation(self):
        '''Policy evaluation'''
        total_reward = self.zero_value
        for _ in msnp.arange(self.num_eval_episode):
            episode_reward = self.zero_value
            state, done = self.msrl.agent_reset()
            while not done:
                done, r, state = self.msrl.agent_act_eval(state)
                r = self.squeeze(r)
                episode_reward += r
            total_reward += episode_reward
        avg_reward = total_reward / self.num_eval_episode
        return avg_reward

