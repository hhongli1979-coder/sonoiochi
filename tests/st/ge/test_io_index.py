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
import pytest
from ge_test_utils import run_testcase

@pytest.mark.level1
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
def test_io_index():
    """
    Description: Test io_index.
    Expectation: The result match with expect.
    """
    run_testcase("run_io_index", "test_io_index_condition_1")
    run_testcase("run_io_index", "test_io_index_condition_2")


from mindspore import context
from mindspore import Tensor, nn
import mindspore.ops as P
import mindspore as ms
import numpy as np
from mindspore.ops import functional as F

# context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")

class LossScaleUpdateCell(nn.Cell):
    def __init__(self):
        super().__init__()

    def construct(self, loss_scale, overflow):
        scaled_loss_scale = loss_scale / 2
        F.assign(loss_scale, scaled_loss_scale)
        return overflow


def rtest_io_index_condition_gpu():
    """
    Description: Test condition loss_scale.
    Expectation: Run without errors and the result is correct.
    """
    class Net(nn.Cell):
        def __init__(self):
            super().__init__()
            self.loss_scale = ms.Parameter(Tensor(5000.0, ms.float32), name="loss_scale")
            self.loss_manager = LossScaleUpdateCell()
            self.assign = P.Assign()

        def construct(self, overflow, a, sens):
            sens = self.loss_scale
            y = self.assign(sens, a)
            if overflow:
                overflow = self.loss_manager(self.loss_scale, overflow)
            return y, self.loss_scale

    # context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")
    net = Net()
    overflow = Tensor(np.array(True), ms.bool_)
    a = Tensor(20000.0, ms.float32)
    s = Tensor(2.0, ms.float32)
    y, loss_scale = net(overflow, a, s)
    print('y =', y.asnumpy())
    print('loss_scale =', loss_scale.asnumpy())
    assert (y.asnumpy() == np.array(20000.0).astype(np.float32)).all()
    assert (loss_scale.asnumpy() == np.array(10000.0).astype(np.float32)).all()


if __name__ == '__main__':
    rtest_io_index_condition_gpu()
