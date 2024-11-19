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
from mindspore.communication import init
from mindspore import nn
from mindspore import ops
from mindspore import Tensor
import os



class Net(nn.Cell):
    def __init__(self):
        super().__init__()
        self.allreduce = ops.AllReduce()
        self.matmul = ops.MatMul()
    
    def construct(self, x, y):
        z = self.matmul(x, y)
        z1 = self.allreduce(z)
        return z1
    
def test_matmul_allreduce():
    """
    Feature: DVM allreduce fusion test.
    Description: msrun dvm all_reduce 8P case.
    Expectation: success
    """
    init()
    x = Tensor(np.random.normal(0,1,[1024, 5120]).astype(np.float16))
    y = Tensor(np.random.normal(0,1,[5120, 2048]).astype(np.float16))
    ms.set_context(mode=ms.GRAPH_MODE)
    ms.set_context(jit_level="O1")
    
    os.environ["MS_ENABLE_DVM_COMM"] = "off"
    normal_net = Net()
    expect = normal_net(x, y).asnumpy()

    os.environ["MS_ENABLE_DVM_COMM"] = "on"
    ms.set_context(graph_kernel_flags="--enable_cluster_ops=AllReduce,MatMul --enable_allreduce_epilogue_fusion=True")
    fusion_net = Net()
    output = fusion_net(x, y).asnumpy()
    
    assert np.allclose(expect, output, 1.e-4, 1.e-7)