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
# ==============================================================================
import os
import subprocess
import pytest
import numpy as np
import mindspore as ms
import mindspore.ops.operations as P
from mindspore.nn import Cell
from mindspore import context, Tensor
from mindspore.common.parameter import Parameter

context.set_context(mode=context.GRAPH_MODE, device_target="GPU")


class SideEffectCastAll(Cell):
    def __init__(self):
        super().__init__()
        self.cast = P.Cast()
        self.dtype = ms.float16
        np.random.seed(5)
        inputs1 = np.random.randn(5, 5)
        inputs2 = np.random.randn(5, 5)
        self.parameter_a = Parameter(Tensor(inputs1, ms.float32), name="a")
        self.parameter_b = Parameter(Tensor(inputs2, ms.float32), name="b")
        self.assign = P.Assign()

    def construct(self, x, y):
        self.assign(self.parameter_a, x)
        out_a = self.cast(self.parameter_a, self.dtype)
        self.assign(self.parameter_b, y)
        out_b = self.cast(self.parameter_b, self.dtype)
        return out_a, out_b


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_side_effect_castall():
    def clear_files():
        os.system("rm verbose_ir_files/*")

    def find_files(file, para):
        output = subprocess.check_output(
            ["grep '%s' verbose_ir_files/%s | wc -l" % (para, file)],
            shell=True)
        out = str(output, 'utf-8').strip()
        return out

    clear_files()
    context.set_context(save_graphs=True)
    net = SideEffectCastAll()
    inputs1 = np.random.randn(5, 5)
    inputs2 = np.random.randn(5, 5)
    net(Tensor(inputs1, ms.float32), Tensor(inputs2, ms.float32))
    result = find_files('hwopt*cast_all*.ir', 'CastAll')
    assert result == '2'
