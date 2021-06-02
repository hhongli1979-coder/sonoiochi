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
"""set generate step lr"""
def _generate_steps_lr(lr_init, steps_per_epoch, total_epoch):
    """
    Applies three steps decay to generate learning rate array.

    Args:
       lr_init(float): init learning rate.
       steps_per_epoch: per steps in an epoch.
       total_epoch:
    Returns:
       np.array, learning rate array.
    """
    total_steps = steps_per_epoch * total_epoch
    lr_each_step = []
    for i in range(total_steps):
        a = i//steps_per_epoch
        if a <= 4:
            lr = lr_init
        elif a > 4:
            lr = lr_init * 0.01
        lr_each_step.append(lr)
    return lr_each_step
