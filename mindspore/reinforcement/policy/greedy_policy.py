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

import mindspore.ops
from policy import policy

class GreedyPolicy(policy.Policy):
    def __init__(self,
                 input_network):
        super(GreedyPolicy, self).__init__()
        self._input_network = input_network
        self.argmax = mindspore.ops.Argmax()

    def construct(self, state):
        actions = self._input_network(state)
        action_max = self.argmax(actions)
        return action_max
