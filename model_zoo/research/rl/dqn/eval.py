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
"""Evaluation for DQN"""

import argparse
import gym
from mindspore import context
from mindspore.common import set_seed
from mindspore.train.serialization import load_checkpoint, load_param_into_net

from train import DQN
from src.config import config_dqn as cfg
from src.agent import Agent

parser = argparse.ArgumentParser(description='MindSpore dqn Example')
parser.add_argument('--device_target', type=str, default="Ascend", choices=['Ascend', 'GPU'],
                    help='device where the code will be implemented (default: Ascend)')
parser.add_argument('--ckpt_path', type=str, default=None, help='if is test, must provide\
                    path where the trained ckpt file')
args = parser.parse_args()
set_seed(1)

if __name__ == "__main__":
    context.set_context(mode=context.GRAPH_MODE, device_target=args.device_target)
    if args.device_target == 'Ascend':
        env = gym.make('CartPole-v1')
        cfg.state_space_dim = env.observation_space.shape[0]
        cfg.action_space_dim = env.action_space.n
        agent = Agent(**cfg)

        # load checkpoint
        if args.ckpt_path:
            param_dict = load_checkpoint(args.ckpt_path)
            not_load_param = load_param_into_net(agent.policy_net, param_dict)
            if not_load_param:
                raise ValueError("Load param into net fail!")

        score = 0
        agent.load_dict()
        for episode in range(50):
            s0 = env.reset()
            total_reward = 1
            while True:
                a0 = agent.eval_act(s0)
                s1, r1, done, _ = env.step(a0)

                if done:
                    r1 = -1

                if done:
                    break

                total_reward += r1
                s0 = s1
            score += total_reward
            print("episode", episode, "total_reward", total_reward)
        print("mean_reward", score / 50)
    else:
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
        dqn = DQN()
        print(dqn.eval_net)
        # set_seed(1)

        if args.ckpt_path:
            param_dict = load_checkpoint(args.ckpt_path)
            print(param_dict)
            not_load_param = load_param_into_net(dqn.eval_net, param_dict)
            if not_load_param:
                raise ValueError("Load param into net fail!")
        score = 0
        for i_episode in range(400):
            s = env.reset()
            ep_r = 0
            while True:
                a, flag = dqn.choose_action(s)
                s_, r, done, info = env.step(a)

                # modify the reward
                x, x_dot, theta, theta_dot = s_
                r1 = (env.x_threshold - abs(x)) / env.x_threshold - 0.8
                r2 = (env.theta_threshold_radians - abs(theta)) / env.theta_threshold_radians - 0.5
                r = r1 + r2

                ep_r += r
                if done:
                    break
                s = s_
            score += ep_r
            print("episode", i_episode, "total_reward", ep_r)
        print("mean_reward", score / 400)

