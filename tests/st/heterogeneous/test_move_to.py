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

import mindspore as ms
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor, mint
from tests.mark_utils import arg_mark


class TestMoveTo:
    def __init__(self, num):
        self.num = num

    def test(self):
        a = Tensor(np.random.randn(self.num).astype(np.float32))
        b = a.move_to("Ascend", memory_transfer="aclnnMoveTo")
        c = b.move_to("CPU", memory_transfer="aclnnMoveTo")
        assert(mint.all(mint.flatten(a.equal(c))))


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", essential_mark="essential")
def test_move_to_0():
    '''
    Feature: Mem offload
    Description: Test memory offload for specific parameter
    Expectation: Train TestNet success
    '''
    t = TestMoveTo(32 // 4 * 1024 * 1024)
    t.test()



@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", essential_mark="essential")
def test_move_to_1():
    '''
    Feature: Mem offload
    Description: Test memory offload for specific parameter
    Expectation: Train TestNet success
    '''
    t = TestMoveTo(512 // 4 * 1024 * 1024)
    t.test()

