# Copyright 2020 Huawei Technologies Co., Ltd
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

"""Checking lamb loss."""

from mindspore import context
from mindspore.nn.optim import Lamb
from mindspore.nn.dynamic_lr import polynomial_decay_lr, warmup_lr
from ..mindspore_test import mindspore_test
from ..utils.model_util import Linreg
from ..utils.model_util import SquaredLoss
from ..pipeline.gradient.check_training import pipeline_for_check_model_loss_for_case_by_case_config

network = Linreg(2)
num_epochs = 1000


def get_warmup_decay_lr():
    learning_rate = 0.1
    end_learning_rate = 0.0001
    total_step = num_epochs*5
    warmp_step = 10
    decay_step = 1000
    power = 1.0
    step_per_epoch = 1
    lr_warmup = warmup_lr(learning_rate, total_step, step_per_epoch, warmp_step)
    lr_decay = polynomial_decay_lr(learning_rate, end_learning_rate, total_step, step_per_epoch, decay_step, power)
    lr = lr_warmup[:warmp_step] + lr_decay[warmp_step:]
    return lr


verification_set = [
    ('Linreg', {
        'block': {
            'model': network,
            'loss': SquaredLoss(),
            'opt': Lamb(network.trainable_params(), get_warmup_decay_lr(), weight_decay=0.01),
            'num_epochs': num_epochs,
            'loss_upper_bound': 0.3,
        },
        'desc_inputs': {
            'true_params': ([2, -3.4], 4.2),
            'num_samples': 100,
            'batch_size': 20,
        }
    })
]

@mindspore_test(pipeline_for_check_model_loss_for_case_by_case_config)
def test_lamb_loss():
    context.set_context(mode=context.GRAPH_MODE)
    return verification_set
