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
'''DQN'''
import numpy as np
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.common.api import ms_function
import mindspore as ms
from mindspore.ops import composite as C
from mindspore.ops import functional as F
from mindspore.common.parameter import Parameter, ParameterTuple
from agents.core.actor import Actor
from agents.core.learner import Learner
from agents.core.agent import Agent
from networks.default_net import DefaultNet
from policy.epsilon_greedy_policy import EpsilonGreedyPolicy
from policy.greedy_policy import GreedyPolicy

_update_opt = C.MultitypeFuncGraph("update_opt")
@_update_opt.register("Tensor", "Tensor")
def _parameter_update(policy_param, target_param):
    assign = P.Assign()
    # TODO: 0.15 is tau value, need to change to a input argument
    new_param = (1 - 0.05) * target_param + 0.05 * policy_param
    output = assign(target_param, new_param)
    return output


class DQNPolicy():
    '''DQN Policy'''
    class PolicyNetWithLossCell(nn.Cell):
        '''DQN policy network with loss cell'''
        def __init__(self, backbone, loss_fn):
            super().__init__(auto_prefix=False)
            self._backbone = backbone
            self._loss_fn = loss_fn
            self.gather = P.GatherD()

        def construct(self, x, a0, label):
            out = self._backbone(x)
            out = self.gather(out, 1, a0)
            loss = self._loss_fn(out, label)
            return loss

    def __init__(self, params):
        self.policy_net = DefaultNet(params['state_space_dim'], params['hidden_size'], params['action_space_dim'])
        self.target_net = DefaultNet(params['state_space_dim'], params['hidden_size'], params['action_space_dim'])

        optimizer = nn.Adam(self.policy_net.trainable_params(), learning_rate=params['lr'])
        loss_fn = nn.MSELoss()
        loss_Q_net = self.PolicyNetWithLossCell(self.policy_net, loss_fn)
        self.policy_net_train = nn.TrainOneStepCell(loss_Q_net, optimizer)
        self.policy_net_train.set_train(mode=True)

        self.init_policy = GreedyPolicy(self.policy_net)
        self.collect_policy = EpsilonGreedyPolicy(self.policy_net, (1, 1), params['epsi_high'],
                                                  params['epsi_low'], params['decay'], params['action_space_dim'])
        self.eval_policy = GreedyPolicy(self.policy_net)


class DQNActor(Actor):
    '''DQN Actor'''
    def __init__(self, params):
        super().__init__()
        self.policy_net = params['policy_net']
        self.target_net = params['target_net']
        self.init_policy = params['init_policy']
        self.collect_policy = params['collect_policy']
        self.eval_policy = params['eval_policy']
        self._env = params['env']
        self.buffer = params['buffer']

        self.id = 0
        self.step = Parameter(Tensor(0, ms.int32), name="step", requires_grad=False)
        self.expand_dims = P.ExpandDims()
        self.reshape = P.Reshape()
        self.ones = P.Ones()
        self.abs = P.Abs()
        self.assign = P.Assign()
        self.hyper_map = C.HyperMap()
        self.select = P.Select()
        self.policy_param = ParameterTuple(self.policy_net.get_parameters())
        self.target_param = ParameterTuple(self.target_net.get_parameters())
        self.reward = Tensor([1,], ms.float32)
        self.penalty = Tensor([-1,], ms.float32)

    def act_init(self, state):
        ts0 = self.expand_dims(state, 0)
        action = self.init_policy(ts0)
        new_state, reward, done = self._env.step(action)
        action = self.reshape(action, (1,))
        my_reward = self.select(done, self.penalty, self.reward)

        self.buffer.insert([state, action, my_reward, new_state])
        return done, reward, new_state

    def act_collect(self, state):
        '''Experience collection'''
        self.step += 1

        ts0 = self.expand_dims(state, 0)
        step_tensor = self.ones((1, 1), ms.float32) * self.step

        action = self.collect_policy(ts0, step_tensor)
        new_state, reward, done = self._env.step(action)
        action = self.reshape(action, (1,))
        my_reward = self.select(done, self.penalty, self.reward)

        self.buffer.insert([state, action, my_reward, new_state])
        return done, reward, new_state

    def act_eval(self, state):
        ts0 = self.expand_dims(state, 0)
        action = self.eval_policy(ts0)
        new_state, reward, done = self._env.step(action)
        return done, reward, new_state

    def update(self, tau):
        assign_result = self.hyper_map(_update_opt, self.policy_param, self.target_param)#, tau)
        return assign_result


class DQNLearner(Learner):
    '''DQN Learner'''
    def __init__(self, params=None):
        super().__init__()
        self.target_net = params['target_net']
        self.policy_net_train = params['policy_net_train']

        self.gamma = Tensor(params['gamma'], ms.float32)
        self.expand_dims = P.ExpandDims()
        self.reshape = P.Reshape()

    def learn(self, samples):
        '''Model update'''
        s0, a0, r1, s1 = samples
        next_state_values = self.target_net(s1)
        next_state_values = next_state_values.max(axis=1)
        r1 = self.reshape(r1, (-1,))

        y_true = r1 + self.gamma * next_state_values
        y_true = self.expand_dims(y_true, 1)

        success = self.policy_net_train(s0, a0, y_true)
        return success