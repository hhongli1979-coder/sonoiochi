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
import os
import re

import numpy as np
import mindspore as ms
import mindspore.nn as nn
import tempfile

from mindspore import Tensor
from mindspore.common.api import _cell_graph_executor
from mindspore.ops import operations as P
from mindspore import context


def find_validate_ir(directory):
    for foldername, _, filenames in os.walk(directory):
        for filename in filenames:
            if filename.endswith('ir') and 'validate' in filename:
                return os.path.join(foldername, filename)
    return ""


def find_file(directory, keyword):
    path = find_validate_ir(directory)
    if not path:
        return False

    with open(path, 'r') as file:
        return re.search(keyword, file.read())
    return False


class Net(nn.Cell):
    """Net definition"""

    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = nn.Dense(128, 768, activation='relu')
        self.fc2 = nn.Dense(128, 768, activation='relu')
        self.fc3 = nn.Dense(128, 768, activation='relu')
        self.fc4 = nn.Dense(768, 768, activation='relu')
        self.relu4 = nn.ReLU()
        self.relu5 = nn.ReLU()
        self.transpose = P.Transpose()
        self.matmul1 = P.MatMul()
        self.matmul2 = P.MatMul()
        self.layer_norm = nn.LayerNorm([768], begin_norm_axis=1, begin_params_axis=1)

    def construct(self, x):
        q = self.fc1(x)
        k = self.fc2(x)
        v = self.fc3(x)
        k = self.transpose(k, (1, 0))
        c = self.relu4(self.matmul1(q, k))
        s = self.relu5(self.matmul2(c, v))
        s = self.fc4(s)
        s = self.layer_norm(s)
        return s


def test_asd_compile():
    """
    Feature: test asd compile.
    Description: test asd compile.
    Expectation: pass.
    """
    os.environ['NPU_ASD_ENABLE'] = '1'
    ms.context.set_auto_parallel_context(
        parallel_mode="data_parallel", device_num=2, enable_parallel_optimizer=True, dataset_strategy="data_parallel")
    temp_dir = tempfile.TemporaryDirectory()
    ms.set_context(save_graphs=True, save_graphs_path=temp_dir.name)
    inputs = Tensor(np.ones([32, 128]).astype(np.float32))
    label = Tensor(np.zeros([32, 768]).astype(np.float32))
    net = Net()
    net.set_train()
    loss = nn.SoftmaxCrossEntropyWithLogits()
    optimizer = nn.AdamWeightDecay(net.trainable_params(), learning_rate=0.1)
    net_with_loss = nn.WithLossCell(net, loss)
    train_network = nn.TrainOneStepCell(net_with_loss, optimizer)
    _cell_graph_executor.compile(train_network, inputs, label)
    context.reset_auto_parallel_context()
    result = find_file(temp_dir.name, r'SilentCheck\(')

    del os.environ['NPU_ASD_ENABLE']
    assert result
