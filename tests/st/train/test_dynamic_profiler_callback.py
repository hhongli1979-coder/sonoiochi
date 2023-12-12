# Copyright 2022 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

"""Start profiling on step in custom training."""
import numpy as np
from mindspore import nn
import mindspore as ms
import os
import socket
import mindspore.dataset as ds
from model.train import ProfilerMonitor


class Net(nn.Cell):
    """The test net"""
    def init(self):
        super(Net, self).init()
        self.fc = nn.Dense(2, 2)

    def construct(self, x):
        return self.fc(x)

def generator():
    for _ in range(10000):
        yield (np.ones([2, 2]).astype(np.float32), np.ones([2]).astype(np.int32))

if name == 'main':
    ms.set_context(mode=ms.GRAPH_MODE, device_target="Ascend")
    profile_call_back = ProfilerMonitor()

    net = Net()
    optimizer = nn.Momentum(net.trainable_params(), 1, 0.9)
    loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True)
    data = ds.GeneratorDataset(generator, ["data", "label"])
    model = ms.Model(net, loss, optimizer)

    model.train(20, data, callbacks=[profile_call_back], dataset_sink_mode=True, sink_size=-1)
    rank_id = int(os.getenv('RANK_ID', '0'))
    sock = [0] * 8
    sock_path = [0] * 8
    sock[rank_id] = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock[rank_id].close()
    sock_path[rank_id] = './ms' + str(rank_id) + '.sock'
    os.remove(sock_path[rank_id])
