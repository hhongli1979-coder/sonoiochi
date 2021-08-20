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

import sys
sys.path.append("../../")
from mindspore import context
import matplotlib.pyplot as plt

from environment.environment import Environment
from agents.core.agent import Agent
import mindspore.nn as nn
from mindspore import Tensor
import mindspore
import numpy as np
import mindspore.numpy as msnp
from networks.default_net import DefaultNet
from agents.core.learner import Learner
from agents.core.actor import Actor
from agents.core.trainer import Trainer
import mindspore.ops as ops
import mindspore.nn.probability.distribution as msd
from mindspore.ops import composite as C
from mindspore.common.api import ms_function
from mindspore.ops import operations as P
from mindspore.common.parameter import Parameter, ParameterTuple
from mindspore_rl.mindspore_rl import MSRL 
from mindspore_rl.session import Session
import time

context.set_context(mode=context.GRAPH_MODE)

_update_opt = C.MultitypeFuncGraph("update_opt")

class PPOPolicy_and_Network():
    class PPOActorNet(nn.Cell):
        def __init__(self, input_size, hidden_size, output_size):
            super().__init__()
            self.linear1_actor = nn.Dense(input_size, hidden_size)
            self.linear_miu_actor = nn.Dense(hidden_size, output_size)
            self.linear_std_actor = nn.Dense(hidden_size, output_size)
            self.relu_actor = nn.ReLU()
            self.tanh_actor = nn.Tanh()
            self.mul_actor = ops.Mul()
            self.softplus_actor = ops.Softplus()

        def construct(self, x):
            #print('in actor net input', x)
            x = self.linear1_actor(x)
            #print('in actor linear1 ', x)
            x = self.relu_actor(x)
            #print('in actor net relu', x)
            ta = self.tanh_actor(self.linear_miu_actor(x))
            #print('in actor net tanh', ta)
            miu = self.mul_actor(ta, 2)
            std = self.linear_std_actor(x)
            #print('in actor net std', std)
            sigma = self.softplus_actor(std)
            return miu, sigma

    class PPOCriticNet(nn.Cell):
        def __init__(self, input_size, hidden_size, output_size):
            super().__init__()
            self.linear1_critic = nn.Dense(input_size, hidden_size)
            self.linear2_critic = nn.Dense(hidden_size, output_size)
            self.relu_critic = nn.ReLU()

        def construct(self, x):
            x = self.relu_critic(self.linear1_critic(x))
            x = self.linear2_critic(x)
            return x
    
    class CriticNNLoss(nn.Cell):
        def __init__(self, critic_net):
            super().__init__(auto_prefix=False)
            self.reduce_mean = ops.ReduceMean()
            self.square = ops.Square()
            self.sub = ops.Sub()
            self.mul = ops.Mul()
            self.add = ops.Add()
            self._critic_net = critic_net
    
        def construct(self, discounted_r, states):
            v = self._critic_net(states)
            advantage = self.sub(discounted_r, v)
            critic_loss = self.reduce_mean(self.square(advantage))
            return critic_loss
    
    
    class ActorNNLoss(nn.Cell):
        def __init__(self, actor_new, epsilon):
            super().__init__(auto_prefix=False)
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
            miu_new, sigma_new = self._actor_new(states)
            prob_new = self.norm_dist_new.prob(actions, miu_new, sigma_new)
            ratio = self.div(prob_new, self.add(prob_old, 1e-5))
            surr = self.mul(ratio, advantage)
            clip_surr = self.mul(C.clip_by_value(ratio, 1.-self.epsilon, 1.+self.epsilon), advantage)
            actor_loss = -self.reduce_mean(self.minimum(surr, clip_surr))
    
            return actor_loss
        
    def __init__(self, params):
        self.actor_net = self.PPOActorNet(params['state_space_dim'], params['hidden_size'],
                                    params['action_space_dim'])
        self.target_net = self.PPOActorNet(params['state_space_dim'], params['hidden_size'],
                                    params['action_space_dim'])
        self.critic_net = self.PPOCriticNet(params['state_space_dim'], params['hidden_size'], 
                                    params['action_space_dim'])

        optimizer_a = nn.Adam(self.actor_net.trainable_params(), 
                                learning_rate=params['alr'])
        optimizer_c = nn.Adam(self.critic_net.trainable_params(), learning_rate=params['clr'])

        loss_critic_net = self.CriticNNLoss(self.critic_net)
        self.critic_net_train = nn.TrainOneStepCell(loss_critic_net, optimizer_c)
        self.critic_net_train.set_train(mode=True)

        loss_actor_net = self.ActorNNLoss(self.actor_net, Tensor(params['epsilon'], mindspore.float32))
        self.actor_net_train = nn.TrainOneStepCell(loss_actor_net, optimizer_a)
        self.actor_net_train.set_train(mode=True)

class PPOActor(Actor):
    def __init__(self, params=None, id=0):
        super(PPOActor, self).__init__()
        self._params_config = params
        self._env = params['env']
        self._buffer = params['buffer']
        self._actor_net = params['actor_net']
        self._target_net = params['target_net']
        self.policy_param = ParameterTuple(self._actor_net.get_parameters())
        self.target_param = ParameterTuple(self._target_net.get_parameters())
        self.squeeze = ops.Squeeze(axis=0)
        self.norm_dist = msd.Normal()
        self.expand_dims = P.ExpandDims()
        self.hyper_map = C.HyperMap()
        self.assign = P.Assign()
        self.reshape = P.Reshape()

    def act(self, state):
        #print('input state', state)
        ts0 = self.expand_dims(state, 0)
        #print('expand', ts0)
        miu, sigma = self._actor_net(ts0)
        #print('miu, sigma', miu, sigma)
        action = self.norm_dist.sample((), miu, sigma)
        #print('action', action)
        action = self.reshape(action, (1,))
        new_state, reward, done = self._env.step(action)
        normalized_reward = (reward+8)/8
        #print('normalised reward', normalized_reward)
        #print('new state', new_state)
        self._buffer.insert([state, action, normalized_reward, new_state])
        return done, reward, new_state

    def update(self):
        assign_result = self.hyper_map(_update_opt, self.policy_param, self.target_param)
        return assign_result

    @_update_opt.register("Tensor", "Tensor")
    def _parameter_update(policy_params, target_params):
        assign = P.Assign()
        output = assign(target_params, policy_params)
        return output

class PPOLearner(Learner):
    def __init__(self, params):
        super(PPOLearner, self).__init__()
        self._params_config = params
        self.gamma = Tensor(self._params_config['gamma'], mindspore.float32)
        self.actor_iter_times = params['actor_iter_times']
        self.critic_iter_times = params['critic_iter_times']
        self._actor_net_train = params['actor_net_train']
        self._critic_net_train = params['critic_net_train']
        self._critic_net = params['critic_net']
        self._actor_old = params['target_net']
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
        self.zero_value = Tensor(0, mindspore.float32)

    def learn(self, state_list, action_list, reward_list, next_state_list):
        # Use the last state to calculate the v_
        s_ = next_state_list[-1]
        s_ = self.expand_dims(s_, 0)
        #print('next state ', s_)

        # vstack all the state, actions into two lists
        #print('state dim', self._params_config['state_space_dim'])
        #print('action dim', self._params_config['action_space_dim'])
        states = self.reshape(state_list, (-1, self._params_config['state_space_dim']))
        #print('state', states)
        actions = self.reshape(action_list, (-1, self._params_config['action_space_dim']))
        #print('actions', actions)

        # Calculate the discounted rewards
        rewards = self.squeeze(reward_list)
        #print('reward', rewards)

        v_ = self._critic_net(s_)
        #print('the v_ is ', v_)

        discounted_r = self.expand_dims(self.zero(rewards), 1)
        #print('discount r', discounted_r)
        for i in msnp.arange(len(rewards)-1, -1, -1):
            v_  =self.add(rewards[i], self.mul(self.gamma, v_))
            discounted_r[i] = self.reshape(v_, (-1, ))

        # Calculate the v by using states list
        v = self._critic_net(states)
        #print('the v is ', v)
        # Use discounted reward and v to calculate advantage
        advantage = self.sub(discounted_r, v)
        #print('the advantage is ', advantage)

        miu_old, sigma_old = self._actor_old(states)
        prob_old = self.norm_dist_old.prob(actions, miu_old, sigma_old)

        # Train the actor net and critic net
        i = self.zero_value
        j = self.zero_value
        loss = self.zero_value

        while i < self.actor_iter_times:
            loss += self._actor_net_train(actions, states, advantage, prob_old)
            i += 1
        while j < self.critic_iter_times:
            loss += self._critic_net_train(discounted_r, states)
            j += 1

        return loss

class PPOTrainer(Trainer):
    def __init__(self, msrl, params=None):
        nn.Cell.__init__(self, auto_prefix=False)
        self.all_ep_r = []
        self._total_reward = Parameter(Tensor(0, mindspore.float32), name='reward', requires_grad=False)
        self.j = Parameter(Tensor(1, mindspore.float32), name='duration_j', requires_grad=False)
        self.zero = Parameter(Tensor(0, mindspore.float32))
        self.one = Parameter(Tensor(1, mindspore.float32))
        self.assign = P.Assign()
        self.squeeze = P.Squeeze()
        self.mod = P.Mod()
        self.equal = P.Equal()
        self.less = P.Less()
        self.duration = params['duration']
        self.batch_size = params['batch_size']
        super(PPOTrainer, self).__init__(msrl)

    def train(self, episode):
        self.init_train()
        for i in range(episode):
            _, total_reward = self.train_one_episode()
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

    @ms_function
    def init_train(self):
        self.msrl.agent_update()
        state, done = self.msrl.agent_reset()
        return done

    @ms_function
    def train_one_episode(self):
        loss = self.zero
        state, _ = self.msrl.agent_reset()
        while(self.less(self.j, self.duration+1)):
            _, r, state = self.msrl.agent_act(state)
            #print('the outpu state is', state,self.j )
            if self.equal(self.mod((self.j), self.batch_size), 0) or self.equal(self.j, self.duration):
                self.msrl.agent_update()

                state_list =  self.msrl.buffers.buffer[0]
                action_list = self.msrl.buffers.buffer[1]
                reward_list = self.msrl.buffers.buffer[2]
                next_state_list = self.msrl.buffers.buffer[3]

                loss += self.msrl.agent_learn(state_list, action_list, reward_list, next_state_list)
                self.msrl.buffer_reset()
            self.j += 1
            r = self.squeeze(r)
            self._total_reward += r
        self.assign(self.j, self.one)
        return loss, self._total_reward


env_params = {'name':'Pendulum-v0'}
policy_params = {
    'epsilon': 0.2,
    'decay': 200,
    'clr': 0.0002,
    'alr': 0.0001,
    'state_space_dim': 0,
    'action_space_dim': 1,
    'hidden_size': 100,
    }

learner_params = {
    'gamma': 0.9,
    'state_space_dim': 0,
    'action_space_dim': 1,
    'actor_iter_times': 10,
    'critic_iter_times': 10
}

trainer_params = {'duration': 200, 'batch_size' :32}

algorithm_config = {        
                'actor':{
                         'number':1, 
                         'type':PPOActor,
                         'params':None,
                         'networks':['actor_net', 'target_net'],
                         'environment':['env'], 
                         'buffer':{'capacity':32, 'shape':[(3,), (1,), (1,),
                             (3,)],'batch_size':1, 
                             'type':[mindspore.float32, mindspore.float32, mindspore.float32, mindspore.float32]
                             }
                         },
                'learner':{
                           'number':1,
                           'type':PPOLearner,
                           'params':learner_params,
                           'networks':['actor_net_train', 'critic_net_train', 
                                       'target_net', 'critic_net']},
                'policy_and_network':{
                            'type':PPOPolicy_and_Network, 
                            'params':policy_params},
                'env':{
                    'type':Environment,
                    'params':env_params},
                }

ppo_session = Session(algorithm_config)
ppo_session.run(type=PPOTrainer, episode=100, params=trainer_params)
