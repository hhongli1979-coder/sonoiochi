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
sys.path.append("../")
import inspect
import importlib
import mindspore
import numpy as np
import copy
import mindspore.nn as nn
from mindspore import Tensor
from mindspore import ms_function
from mindspore import ops

from agents.core.agent import Agent
from multiprocessing import Process, Queue, Condition, Value
from .replaybuffer import ReplayBuffer

class MSRL(nn.Cell):
    '''
    The MSRL class provides the API for reinforcement algorithm development. It
    expose the following API to the user.

        agent_act_init
        agent_act_collect
        agent_act_eval
        agent_act
        agent_reset
        sample_buffer
        agent_learn

    Args:
        config(dict): provides the algorithm configuration.

    Example:


    '''
    def __init__(self, config):
        super().__init__()
        self.actors = []
        self.learner = None
        self.trainer = None
        self.policies = {}
        self.network = {}
        self.envs = []
        self.agent = None
        self.buffers = []


        #apis
        self.agent_act_init = None
        self.agent_act_collect = None
        self.agent_act_eval = None
        self.agent_act = None
        self.update_buffer = None
        self.agent_reset = None
        self.sample_buffer = None
        self.agent_learn = None
        self.buffer_full = None

        self.init(config)

    def _create_instance(self, sub_config, id=None):
        class_type = sub_config['type']
        params = sub_config['params']
        if id ==None:
            obj = class_type(params)
        else:
            obj = class_type(params, id)
        return obj

    def init(self, config):
        env = self._create_instance(config['env'])
        state_space_dim = env.state_space_dim
        config['policy_and_network']['params']['state_space_dim'] = state_space_dim

        #special cases
        if config['policy_and_network']['params']['action_space_dim'] == 0:
            action_space_dim = env.action_space_dim
            config['policy_and_network']['params']['action_space_dim'] = action_space_dim

        policy_and_network = self._create_instance(config['policy_and_network'])

        if config['actor']['params'] == None:
            config['actor']['params'] = {}
        if config['learner']['params'] == None:
            config['learner']['params'] = {}

        if 'policies' in config['actor']:
            for key in config['actor']['policies']:
                for attr in inspect.getmembers(policy_and_network):
                    if key == attr[0]:
                        config['actor']['params'][key] = attr[1]

        if 'networks' in config['actor']:
            for key in config['actor']['networks']:
                for attr in inspect.getmembers(policy_and_network):
                    if key == attr[0]:
                        config['actor']['params'][key] = attr[1]
                        #network[key] = attr[1]
        if 'environment' in config['actor']:
            config['actor']['params']['env'] = env
        if 'buffer' in config['actor']: #doesn't work for multi buffer
            conf = config['actor']['buffer']
            capacity = conf['capacity']
            buffer_shapes = conf['shape']
            batch_size = conf['batch_size']
            types = conf['type']
            #self.buffers.append(ReplayBuffer(batch_size, capacity, buffer_shapes, types))
            self.buffers = ReplayBuffer(batch_size, capacity, buffer_shapes, types)
            config['actor']['params']['buffer'] = self.buffers

        if 'networks' in config['learner']:
            for key in config['learner']['networks']:
                for attr in inspect.getmembers(policy_and_network):
                    if key == attr[0]:
                        config['learner']['params'][key] = attr[1]

        actor_num = config['actor']['number']

        if actor_num == 1:
            self.actors = self._create_instance(config['actor'])
            self.envs = env
        else:
            #not right, fix later with PPO
            for i in range(actor_num):
                self.actors.append(self._create_instance(config['actor'], i))

        if 'state_space_dim' in config['learner']['params']:
            config['learner']['params']['state_space_dim'] = env.state_space_dim

        self.learner = self._create_instance(config['learner'])
        self.agent = Agent(actor_num, self.actors, self.learner)

        select_act = 1
        for attr in inspect.getmembers(self.actors):
            if 'act' == attr[0]:
                select_act = 0

        if select_act == 0:
            self.agent_act = self.actors.act
        else:
            self.agent_act_init = self.actors.act_init
            self.agent_act_collect = self.actors.act_collect
            self.agent_act_eval = self.actors.act_eval
        self.agent_update = self.actors.update
        self.update_buffer = self.buffers.insert
        self.agent_reset = self.actors.reset_actor
        self.sample_buffer = self.buffers.sample
        self.agent_learn = self.learner.learn
        self.buffer_full = self.buffers.full
        self.buffer_reset = self.buffers.reset

    def get_buffer(self, id=0):
        return self.buffers
