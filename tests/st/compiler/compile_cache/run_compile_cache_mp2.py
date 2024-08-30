# Copyright 2023 Huawei Technologies Co., Ltd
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
import sys
import numpy as np
import mindspore as ms
from mindspore import context
from mindspore import Tensor
from mindspore.train import Model
from mindspore.nn.wrap.cell_wrapper import PipelineCell
from mindspore.communication import init
from mindspore.nn.optim import Momentum
import mindspore.dataset as ds
from run_compile_cache_mp import MyIter, Net

ms.set_seed(1)
context.set_context(mode=context.GRAPH_MODE, enable_compile_cache=True, compile_cache_path=sys.argv[1])
context.set_context(jit_config={"jit_level": "O1"})
context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", pipeline_stages=8)
init()
data1 = Tensor(np.ones([32, 64]), dtype=ms.float32)
net = PipelineCell(Net(), 8)
learning_rate = 0.01
momentum = 0.9
optimizer = Momentum(filter(lambda x: x.requires_grad, net.get_parameters()), learning_rate, momentum)
model = Model(net, optimizer=optimizer)
dataset = ds.GeneratorDataset(source=MyIter(data1, 1), column_names=["data"])
model.build(dataset)
context.set_context(enable_compile_cache=False)
