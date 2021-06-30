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
"""Train DQN and get checkpoint files."""

import os
import argparse
from mindspore.common import set_seed
from mindspore.train.serialization import save_checkpoint
from src.config import config_dqn as cfg
from src.agent import Agent
import timeit
from datetime import datetime

import gym
import mindspore.nn as nn
import numpy
from memory_profiler import profile
from mindspore.ops import composite as C
import mindspore.ops.operations as P
from mindspore.ops import functional as F
import numpy as np
from mindspore import Tensor, context
from mindspore.common.initializer import Normal
from mindspore.train.serialization import load_param_into_net
from utils.Loss_my import Loss
import pandas
import mindspore.common.dtype as mstype
from rich.progress import track

parser = argparse.ArgumentParser(description='MindSpore dqn Example')
parser.add_argument('--device_target', type=str, default="GPU", choices=['Ascend', 'GPU'],
                    help='device where the code will be implemented (default: Ascend)')
parser.add_argument('--ckpt_path', type=str, default="./ckpt", help='if is test, must provide\
                    path where the trained ckpt file')
args = parser.parse_args()



BATCH_SIZE = 32
LR = 0.01  # learning rate
EPSILON = 0.9  # greedy policy
GAMMA = 0.9  # reward discount
TARGET_REPLACE_ITER = 100  # target update frequency
MEMORY_CAPACITY = 2000  # 2000
env = gym.make('CartPole-v0')
env = env.unwrapped
N_ACTIONS = env.action_space.n
N_STATES = env.observation_space.shape[0]
ENV_A_SHAPE = 0 if isinstance(env.action_space.sample(),
                              int) else env.action_space.sample().shape  # to confirm the shape


# set_seed(1)

def save_ckpt(path, model, ckpt_name):
    if not os.path.exists(path):
        os.makedirs(path)

    ckpt_name = path + ckpt_name
    save_checkpoint(model, ckpt_name)


class WithMyLossCell(nn.Cell):
    def __init__(self, backbone, loss_fn):
        super(WithMyLossCell, self).__init__(auto_prefix=False)
        self._backbone = backbone
        self._loss_fn = loss_fn
        self.gather = P.GatherD()

    def construct(self, data, label, index):
        out = self._backbone(data)
        out = self.gather(out, 1, index)
        return self._loss_fn(out, label)


class MyLoss(Loss):
    def __init__(self):
        super(MyLoss, self).__init__()
        # self.cast = P.Cast()
        self.gather = P.GatherD()
        # self.print = P.Print()

    def construct(self, data, label, index):
        out = self.gather(data, 1, index)  # self.cast(index, mstype.int32)
        x = F.square(out - label)
        loss = self.get_loss(x)
        # self.print(loss)
        return loss


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        # weight = Normal(0.1)
        self.fc1 = nn.Dense(N_STATES, 50, activation='relu')
        self.out = nn.Dense(50, N_ACTIONS)

    def construct(self, x):
        x = self.fc1(x)
        actions_value = self.out(x)
        return actions_value


class DQN(object):
    def __init__(self):
        self.eval_net, self.target_net = Net(), Net()
        self.eval_net.training = True
        self.eval_net.requires_grad = True
        # self.eval_net.training = True
        self.learn_step_counter = 0  # for target updating
        self.memory_counter = 0  # for storing memory
        self.memory = np.zeros((MEMORY_CAPACITY, N_STATES * 2 + 2))  # initialize memory
        self.optimizer = nn.Adam(self.eval_net.trainable_params(), learning_rate=LR)
        self.loss_func = nn.MSELoss()
        self.loss_net = WithMyLossCell(self.eval_net, self.loss_func)
        self.train_net = nn.TrainOneStepCell(self.loss_net, self.optimizer)
        self.train_net.set_train()

        self.cast = P.Cast()
        self.expand = P.ExpandDims()
        self.reshape = P.Reshape()
        self.argmax = P.ArgMaxWithValue(axis=1, keep_dims=True)
        self.gather = P.GatherD()

        from torch.utils.tensorboard import SummaryWriter
        TIMESTAMP = "{0:%Y-%m-%dT%H-%M-%S/}".format(datetime.now())
        ...
        train_log_dir = './logs/minsdpore_dqn/' + TIMESTAMP
        self.writer = SummaryWriter(train_log_dir)

    def choose_action(self, x):
        # x = self.cast(Tensor(x), mstype.float32)
        # x = self.expand(x, 0)
        flag_com = False
        if np.random.uniform() < EPSILON:
            # x = np.expand_dims(x, axis=0)
            x = Tensor(x, mstype.float32)
            x = self.expand(x, 0)
            # greedy
            actions_value = self.eval_net.construct(x)
            action = actions_value.asnumpy()
            action = np.argmax(action)
            flag_com = True

        else:  # random
            action = np.random.randint(0, N_ACTIONS)
            action = action if ENV_A_SHAPE == 0 else self.reshape(action, ENV_A_SHAPE)
        return action, flag_com

    def store_transition(self, s, a, r, s_):
        transition = np.hstack((s, [a, r], s_))
        # replace the old memory with new memory
        index = self.memory_counter % MEMORY_CAPACITY
        self.memory[index, :] = transition
        self.memory_counter += 1

    def learn(self, epoch):
        # self.target_net.set_grad(False)
        # target parameter update
        if self.learn_step_counter % TARGET_REPLACE_ITER == 0:
            load_param_into_net(self.target_net, self.eval_net.parameters_dict())

        self.learn_step_counter += 1

        # sample batch transitions
        sample_index = np.random.choice(MEMORY_CAPACITY, BATCH_SIZE)
        b_memory = self.memory[sample_index, :]
        b_s = Tensor(b_memory[:, :N_STATES], mstype.float32)
        b_a = Tensor(b_memory[:, N_STATES:N_STATES + 1].astype(int), mstype.int32)
        b_r = Tensor(b_memory[:, N_STATES + 1:N_STATES + 2], mstype.float32)
        b_s_ = Tensor(b_memory[:, -N_STATES:], mstype.float32)

        q_next = self.target_net(b_s_)
        q_next_numpy = q_next.asnumpy()
        tem_ = Tensor(np.max(q_next_numpy, axis=1).reshape(-1, 1))
        q_target = b_r + GAMMA * tem_

        loss = self.train_net(b_s, q_target, b_a)
        self.writer.add_scalar('loss', loss.asnumpy(), epoch)


# @profile(precision=4, stream=open('memory_profiler.log', 'w+'))
def run():
    rewards = []
    dqn = DQN()
    count = 0
    times = []

    print('\nCollecting experience...')
    for i_episode in range(400):
        s = env.reset()
        ep_r = 0
        while True:
            start = timeit.default_timer()
            a, flag = dqn.choose_action(s)
            s_, r, done, info = env.step(a)

            # modify the reward
            x, x_dot, theta, theta_dot = s_
            r1 = (env.x_threshold - abs(x)) / env.x_threshold - 0.8
            r2 = (env.theta_threshold_radians - abs(theta)) / env.theta_threshold_radians - 0.5
            r = r1 + r2

            if flag:
                end = timeit.default_timer()
                differences = end - start
                times.append(differences)
                dqn.writer.add_scalar('times', differences, count)
                count += 1
                # pass

            dqn.store_transition(s, a, r, s_)

            ep_r += r
            if dqn.memory_counter > MEMORY_CAPACITY:
                dqn.learn(i_episode)
                if done:
                    print('Ep: ', i_episode,
                          '| Ep_r: ', round(ep_r, 2))
                    dqn.writer.add_scalar('reward', round(ep_r, 2), i_episode)
                    rewards.append(round(ep_r, 2))
            if done:
                break
            s = s_
    env.close()
    dqn.writer.close()
    save_ckpt(os.path.realpath(args.ckpt_path), dqn.eval_net, "/dqn_gpu.ckpt")
    rewards_numpy = np.array(rewards)

    times.remove(min(times))
    times.remove(max(times))
    times_numpy = np.array(times)

    return [rewards_numpy.mean(), times_numpy.mean()]
    # df_res = pandas.DataFrame(rewards)
    # df_res.to_csv('rewards_mindspore.csv', sep='\t')
    # df_time = pandas.DataFrame(times)
    # df_time.to_csv('times_mindspore.csv', sep='\t')


if __name__ == "__main__":
    context.set_context(mode=context.GRAPH_MODE, device_target=args.device_target)

    if args.device_target == 'Ascend':
        set_seed(1)
        # Enable graph kernel

        env = gym.make('CartPole-v1')
        cfg.state_space_dim = env.observation_space.shape[0]
        cfg.action_space_dim = env.action_space.n
        agent = Agent(**cfg)
        agent.load_dict()

        for episode in range(300):
            s0 = env.reset()
            total_reward = 1
            while True:
                a0 = agent.act(s0)
                s1, r1, done, _ = env.step(a0)

                if done:
                    r1 = -1

                agent.put(s0, a0, r1, s1)

                if done:
                    break

                total_reward += r1
                s0 = s1
                agent.learn()
            agent.load_dict()
            print("episode", episode, "total_reward", total_reward)
        save_ckpt(os.path.realpath(args.ckpt_path), agent.policy_net, "/dqn_ascend.ckpt")

    else:
        # context.set_context(enable_graph_kernel=True, graph_kernel_flags="--enable_parallel_fusion")
        res = []

        for i in track(range(1)):
            res.append(run())
            print('the %sth time testing' % (i + 1))

        df_res = pandas.DataFrame(res)
        df_res.columns = ['reward_avg', 'time_avg']
        df_res.index = df_res.index + 1
        df_res.to_csv('res_mindspore.csv', sep='\t')


