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
"""dqn example."""
import sys
sys.path.append("../../")

import mindspore as ms
from mindspore import context
from agents.dqn.dqn import DQNActor, DQNLearner, DQNPolicy
from agents.dqn.dqn_trainer import DQNTrainer
from environment.environment import Environment
from mindspore_rl.session import Session

learner_params = {'gamma': 0.99}
trainer_params = {'agent': 'agent', 'buffer': 'buffer', 'eval_interval': 100, 'num_eval_episode': 10}
env_params = {'name': 'CartPole-v0'}
policy_params = {
    'epsi_high': 0.9,
    'epsi_low': 0.05,
    'decay': 200,
    'lr': 0.001,
    'state_space_dim': 0,
    'action_space_dim': 0,
    'hidden_size': 100,
}


algorithm_config = {
    'actor': {
        'number': 1,
        'type': DQNActor,
        'params': None,
        'policies': ['init_policy', 'collect_policy', 'eval_policy'],
        'networks': ['policy_net', 'target_net'],
        'environment': ['env'],
        'buffer': {'capacity': 100000, 'shape': [(4,), (1,), (1,), (4,)],
                   'batch_size': 512,
                   'type': [ms.float32, ms.int32, ms.float32, ms.float32]},
        },
    'learner': {
        'number': 1,
        'type': DQNLearner,
        'params': learner_params,
        'networks': ['target_net', 'policy_net_train']},
    'policy_and_network': {
        'type': DQNPolicy,
        'params': policy_params},
    'env': {
        'type': Environment,
        'params': env_params
    }
}

context.set_context(mode=context.GRAPH_MODE)
dqn_session = Session(algorithm_config)
dqn_session.run(type=DQNTrainer, episode=1000, params=trainer_params)
