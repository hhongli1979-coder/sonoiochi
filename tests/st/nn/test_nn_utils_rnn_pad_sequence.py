# Copyright 2024 Huawei Technologies Co., Ltd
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
import pytest
import mindspore as ms
from mindspore import Tensor
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK', 'GE'])
def test_pad_sequence(mode):
    """
    Feature: nn.utils.rnn.pad_sequence
    Description: Verify the result of nn.utils.rnn.pad_sequence.
    Expectation: success
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level='O0')
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level='O2')
    input_1 = Tensor(np.array([[0, 1], [1, 2]]), ms.float32)
    input_2 = Tensor(np.array([[2, 3]]), ms.float32)
    input_3 = Tensor(np.array([[0, 0], [1, 1], [2, 2]]), ms.float32)
    output = ms.nn.utils.rnn.pad_sequence((input_1, input_2, input_3),
                                          batch_first=False, padding_value=8, padding_side='left')
    expect_output = Tensor(np.array([[[8, 8], [8, 8], [0, 0]], [[0, 1], [8, 8], [1, 1]], [[1, 2], [2, 3], [2, 2]]]),
                           ms.float32)
    np.testing.assert_allclose(output.asnumpy(), expect_output)
