# Copyright 2022 Huawei Technologies Co., Ltd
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
import numpy as np
import mindspore
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops.operations._rl_inner_ops import UniformReplayBufferCreate
from mindspore.ops.operations._rl_inner_ops import UniformReplayBufferPush
from mindspore.ops.operations._rl_inner_ops import UniformReplayBufferSample
from mindspore.ops.operations._rl_inner_ops import UniformReplayBufferDestroy


class UniformReplayBuffer(nn.Cell):
    def __init__(self, capacity, sample_size, shapes, dtypes, seed0, seed1):
        super(UniformReplayBuffer, self).__init__()
        handle = UniformReplayBufferCreate(capacity, shapes, dtypes, seed0, seed1)().asnumpy().item()
        self.push_op = UniformReplayBufferPush(handle).add_prim_attr('side_effect_io', True)
        self.sample_op = UniformReplayBufferSample(handle, sample_size, shapes, dtypes)
        self.destroy_op = UniformReplayBufferDestroy(handle).add_prim_attr('side_effect_io', True)

    def push(self, *transition):
        return self.push_op(transition)

    def sample(self):
        return self.sample_op()

    def destroy(self):
        return self.destroy_op()


def test_priority_replay_buffer_ops():
    """
    Feature: UniformReplayBuffer used in Reinforcement Learning.
    Description: test cases UniformReplayBuffer.
    Expectation: push, sample, update operators result correct.
    """
    capacity = 200
    batch_size = 32
    state_shape, state_dtype = (17,), mindspore.float32
    action_shape, action_dtype = (6,), mindspore.int32
    shapes = (state_shape, action_shape)
    dtypes = (state_dtype, action_dtype)
    prb = UniformReplayBuffer(capacity, batch_size, shapes, dtypes, seed0=0, seed1=42)

    # Push 100 timestep transitions to priority replay buffer.
    for i in range(100):
        state = Tensor(np.ones(state_shape) * i, state_dtype)
        action = Tensor(np.ones(action_shape) * i, action_dtype)
        prb.push(state, action)

    # Sample a batch of transitions, the indices should be consist with transition.
    states, actions = prb.sample()
    assert np.allclose(states.asnumpy()[0], actions.asnumpy()[0])

    prb.destroy()
