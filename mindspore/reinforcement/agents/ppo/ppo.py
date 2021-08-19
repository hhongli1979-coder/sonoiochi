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

from agents.core.agent import Agent
import mindspore.nn as nn
from mindspore import Tensor
import mindspore
import numpy as np
import mindspore.numpy as msnp
from networks.default_net import DefaultNet
from agents.core.learner import Learner
from agents.core.actor import Actor
import mindspore.ops as ops
import mindspore.nn.probability.distribution as msd
from mindspore.ops import composite as C
from mindspore.common.api import ms_function
from mindspore.ops import operations as P
from mindspore.common.parameter import Parameter, ParameterTuple

_update_opt = C.MultitypeFuncGraph("update_opt")

class PPOAgent(Agent):
    def __init__(self,
                 params,
                 num_actor=1,
                 optimizer_a=None,
                 optimizer_c=None,
                 actor_net_new=None,
                 actor_net_old=None,
                 critic_net=None):
        nn.Cell.__init__(self, auto_prefix=True)

        self._params_config = params

        if actor_net_new is None:
            self._actor_net_new = PPOActorNet(params['state_space_dim'], params['hidden_size'],
                                              params['action_space_dim'])
        else:
            self._actor_net_new = actor_net_new

        if actor_net_old is None:
            self._actor_net_old = PPOActorNet(params['state_space_dim'], params['hidden_size'],
                                              params['action_space_dim'])
        else:
            self._actor_net_old = actor_net_old

        if critic_net is None:
            self._critic_net = PPOCriticNet(
                params['state_space_dim'], params['hidden_size'], params['action_space_dim'])
        else:
            self._critic_net = critic_net

        if optimizer_a is None:
            self._optimizer_a = nn.Adam(
                self._actor_net_new.trainable_params(), learning_rate=params['alr'])
        else:
            self._optimizer_a = optimizer_a

        if optimizer_c is None:
            self._optimizer_c = nn.Adam(
                self._critic_net.trainable_params(), learning_rate=params['clr'])
        else:
            self._optimizer_c = optimizer_c

        self._loss_critic_net = CriticNNLoss(self._critic_net)
        self._critic_net_train = nn.TrainOneStepCell(
            self._loss_critic_net, self._optimizer_c)
        self._critic_net_train.set_train(mode=True)

        self._loss_actor_net = ActorNNLoss(
            self._actor_net_new, Tensor(self._params_config['epsilon'], mindspore.float32))
        self._actor_net_train = nn.TrainOneStepCell(
            self._loss_actor_net, self._optimizer_a)
        self._actor_net_train.set_train(mode=True)

        self._learner = PPOLearner(
            self._params_config, self._actor_net_old, self._critic_net, self._actor_net_train, self._critic_net_train)
        self._actors = PPOActor(self._actor_net_new, self._actor_net_old, self._params_config)

        # super(PPOAgent, self).__init__(self._actors, self._learner, num_actor)

    # @ms_function
    def act(self, state, idx=0):
        # return self._actors[idx].run(buffer, policy)
        done, reward, state = self._actors.run(state)
        return done, reward, state

    # @ms_function
    def learn(self, state_list, action_list, reward_list, next_state_list):
        # Invoke the run function in learner to update the policy net
        return self._learner.run(state_list, action_list, reward_list, next_state_list)

    # @ms_function
    def update(self, idx=0):
        # self._actors[idx].update(self._target_net)
        return self._actors.update()

    # @ms_function
    def reset_agent(self):
        return self._actors.reset_actor()

    # @ms_function
    def update_and_reset(self):
        self._actors.update()
        state, done = self._actors.reset_actor()
        return state, done


class PPOActor(Actor):
    def __init__(self, actor_net, target_net, params):
        super(PPOActor, self).__init__()
        self._actor_net = actor_net
        self._params_config = params
        self._target_net = target_net
        self.policy_param = ParameterTuple(self._actor_net.get_parameters())
        self.target_param = ParameterTuple(self._target_net.get_parameters())
        self.squeeze = ops.Squeeze(axis=0)
        self.norm_dist = msd.Normal()
        self.expand_dims = P.ExpandDims()
        self.hyper_map = C.HyperMap()
        self.assign = P.Assign()
        self.reshape = P.Reshape()

    def run(self, state):
        ts0 = self.expand_dims(state, 0)
        # return a normal distribution
        miu, sigma = self._actor_net(ts0)
        action = self.norm_dist.sample((), miu, sigma)
        action = self.reshape(action, (1,))
        # Interact with environment and generate new experience
        new_state, reward, done = self._env.step(action)
        normalized_reward = (reward+8)/8
        # Insert the experience into buffer
        self._env.replaybuffer.insert([state, action, normalized_reward, new_state])
        return done, reward, new_state

    # @ms_function
    def update(self):
        assign_result = self.hyper_map(_update_opt, self.policy_param, self.target_param)
        return assign_result

    @_update_opt.register("Tensor", "Tensor")
    def _parameter_update(policy_params, target_params):
        assign = P.Assign()
        output = assign(target_params, policy_params)
        return output


class PPOLearner(Learner):
    def __init__(self, params, actor_old, critic_net, actor_net_train, critic_net_train):
        super(PPOLearner, self).__init__()
        self._params_config = params
        self.gamma = Tensor(self._params_config['gamma'], mindspore.float32)
        self._actor_net_train = actor_net_train
        self._critic_net_train = critic_net_train
        self._critic_net = critic_net
        self._actor_old = actor_old
        self.sub = ops.Sub()
        self.mul = ops.Mul()
        self.add = ops.Add()
        self.zero = ops.ZerosLike()
        self.reshape = ops.Reshape()
        self.expand_dims = ops.ExpandDims()
        self.norm_dist_old = msd.Normal()
        self.stack = P.Stack()
        self.assign = P.Assign()
        self.squeeze = P.Squeeze()

    def run(self, state_list, action_list, reward_list, next_state_list):

        # Use the last state to calculate the v_
        s_ = next_state_list[-1]
        s_ = self.expand_dims(s_, 0)

        # vstack all the state, actions into two lists
        states = self.reshape(state_list, (-1, self._params_config['state_space_dim']))
        actions = self.reshape(action_list, (-1, self._params_config['action_space_dim']))

        # Calculate the discounted rewards
        rewards = self.squeeze(reward_list)

        v_ = self._critic_net(s_)

        discounted_r = self.expand_dims(self.zero(rewards), 1)
        for i in msnp.arange(len(rewards)-1, -1, -1):
            v_  =self.add(rewards[i], self.mul(self.gamma, v_))
            discounted_r[i] = self.reshape(v_, (-1, ))

        # Calculate the v by using states list
        v = self._critic_net(states)
        # Use discounted reward and v to calculate advantage
        advantage = self.sub(discounted_r, v)

        miu_old, sigma_old = self._actor_old(states)
        prob_old = self.norm_dist_old.prob(actions, miu_old, sigma_old)

        # Train the actor net and critic net
        for actor_iter in msnp.arange(self._params_config['actor_iter_times']):
            self._actor_net_train(actions, states, advantage, prob_old)
        for critic_iter in msnp.arange(self._params_config['critic_iter_times']):
            self._critic_net_train(discounted_r, states)

        return advantage

class PPOActorNet(nn.Cell):
    def __init__(self, input_size, hidden_size, output_size):
        super(PPOActorNet, self).__init__()
        self.linear1_actor = nn.Dense(input_size, hidden_size)
        self.linear_miu_actor = nn.Dense(hidden_size, output_size)
        self.linear_std_actor = nn.Dense(hidden_size, output_size)
        self.relu_actor = nn.ReLU()
        self.tanh_actor = nn.Tanh()
        self.mul_actor = ops.Mul()
        self.softplus_actor = ops.Softplus()

    def construct(self, x):
        x = self.relu_actor(self.linear1_actor(x))
        miu = self.mul_actor(self.tanh_actor(self.linear_miu_actor(x)), 2)
        sigma = self.softplus_actor(self.linear_std_actor(x))
        return miu, sigma


class PPOCriticNet(nn.Cell):
    def __init__(self, input_size, hidden_size, output_size):
        super(PPOCriticNet, self).__init__()
        self.linear1_critic = nn.Dense(input_size, hidden_size)
        self.linear2_critic = nn.Dense(hidden_size, output_size)
        self.relu_critic = nn.ReLU()

    def construct(self, x):
        x = self.relu_critic(self.linear1_critic(x))
        x = self.linear2_critic(x)
        return x


class CriticNNLoss(nn.Cell):
    def __init__(self, critic_net):
        super(CriticNNLoss, self).__init__(auto_prefix=False)
        self.reduce_mean = ops.ReduceMean()
        self.square = ops.Square()
        self.sub = ops.Sub()
        self.mul = ops.Mul()
        self.add = ops.Add()
        self._critic_net = critic_net

    def construct(self, discounted_r, states):
        # Calculate the v by using states list
        v = self._critic_net(states)
        # Use discounted reward and v to calculate advantage
        advantage = self.sub(discounted_r, v)
        critic_loss = self.reduce_mean(self.square(advantage))
        return critic_loss


class ActorNNLoss(nn.Cell):
    def __init__(self, actor_new, epsilon):
        super(ActorNNLoss, self).__init__(auto_prefix=False)
        self._actor_new = actor_new
        self.epsilon = epsilon
        self.reduce_mean = ops.ReduceMean()
        self.div = ops.Div()
        self.mul = ops.Mul()
        self.minimum = ops.Minimum()
        self.norm_dist_new = msd.Normal()
        self.add = ops.Add()
        self.sub = ops.Sub()

    def construct(self, actions, states, advantage, prob_old):

        # Create normal distribution
        miu_new, sigma_new = self._actor_new(states)
        # Use normal dist to calculate the prob
        prob_new = self.norm_dist_new.prob(actions, miu_new, sigma_new)
        # Calculate the ratio and surr
        ratio = self.div(prob_new, self.add(prob_old, 1e-5))
        surr = self.mul(ratio, advantage)
        clip_surr = self.mul(C.clip_by_value(ratio, 1.-self.epsilon, 1.+self.epsilon), advantage)
        actor_loss = -self.reduce_mean(self.minimum(surr, clip_surr))

        return actor_loss
