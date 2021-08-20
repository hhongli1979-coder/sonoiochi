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
from mindspore import context
from mindspore import ms_function
from agents.core.agent import Agent
from multiprocessing import Process, Queue, Condition, Value
from .mindspore_rl import MSRL 
from .replaybuffer import ReplayBuffer
import time

class Session():
    def __init__(self, config):
        super().__init__()
        self.msrl = MSRL(config)

    def run(self, type=None, episode=0, eval_interval=0, params=None):
        if type:
            if params == None:
                trainer = type(params)
            else:
                trainer = type(self.msrl, params)
            st = time.time()
            trainer.train(episode)#, params['duration'])
            print('training time ', time.time()-st)
