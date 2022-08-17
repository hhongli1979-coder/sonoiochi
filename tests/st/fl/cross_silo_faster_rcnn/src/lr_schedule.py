# Copyright 2020-2021 Huawei Technologies Co., Ltd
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
"""lr generator for fasterrcnn"""
import math

def linear_warmup_learning_rate(current_step, warmup_steps, base_lr, init_lr):
    r"""
    Linear Warmup is a learning rate schedule where we linearly increase the learning rate from a low rate to
    a constant rate thereafter. This reduces volatility in the early stages of training.

    Refer to paper `Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour <https://arxiv.org/abs/1706.02677>`_.

    The formulas are as follows,

    .. math::
        \eta_{t} = \eta_{init} + \left(\eta_{base} - \eta_{init}\right) / T_{warmup} * T_{cur}.

    :math:`\eta_{t}` represents learning rate of current iteration,
    :math:`\eta_{init}` represents initial learning rate ,
    :math:`\eta_{base}` represents base learning rate ,
    :math:`T_{warmup}` represents number of iterations in warmup stage ,
    :math:`T_{cur}` represents current iterations ,

    Args:
        current_step (int): current step.
        warmup_steps (int): step number in warmup stage.
        base_lr (float): base learning rate during warmup`.
        init_lr (float): init learning rate during warmup`.

    Returns:
        int.

    Examples:
        >>> lr = linear_warmup_learning_rate(100, 500, 0.01, 0.000625)
        >>> print(lr)
        0.0025
    """
    lr_inc = (float(base_lr) - float(init_lr)) / float(warmup_steps)
    learning_rate = float(init_lr) + lr_inc * current_step
    return learning_rate

def a_cosine_learning_rate(current_step, base_lr, warmup_steps, decay_steps):
    base = float(current_step - warmup_steps) / float(decay_steps)
    learning_rate = (1 + math.cos(base * math.pi)) / 2 * base_lr
    return learning_rate

def dynamic_lr(config, steps_per_epoch):
    """dynamic learning rate generator"""
    base_lr = config.base_lr
    total_steps = steps_per_epoch * (config.epoch_size + 1)
    warmup_steps = int(config.warmup_step)
    lr = []
    for i in range(total_steps):
        if i < warmup_steps:
            lr.append(linear_warmup_learning_rate(i, warmup_steps, base_lr, base_lr * config.warmup_ratio))
        else:
            lr.append(a_cosine_learning_rate(i, base_lr, warmup_steps, total_steps))

    return lr
