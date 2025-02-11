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
# ============================================================================

import os
import math
import numpy as np
import mindspore.nn as nn
import mindspore as ms
from mindspore.communication.management import init
from mindspore import ops
from mindspore.train import CheckpointConfig
from mindspore.train import ModelCheckpoint
from mindspore.train import LossMonitor
from mindspore.train import Model
from mindspore import nn, ops
from mindspore.communication import init
from mindspore import context
from mindspore.context import ParallelMode
from mindspore.parallel.auto_parallel import AutoParallel
from mindspore.nn.utils import no_init_parameters
from mindspore.common.initializer import initializer, HeUniform
from .model_parallel import FakeData, FakeDataInitMode

class ParallelNetwork(nn.Cell):
    """ParallelNetwork"""
    def __init__(self, strategy=None):
        super().__init__()
        self.flatten = ops.Flatten()
        self.fc1_weight = ms.Parameter(initializer(HeUniform(math.sqrt(5)), shape=[16,10], dtype=ms.float32), name = "fc1")
        self.matmul1 = ops.MatMul().shard(strategy)
        self.relu1 = ops.ReLU()

    def construct(self, x):
        x = self.flatten(x)
        x = self.matmul1(x, self.fc1_weight)
        x = self.relu1(x)
        return x

class CustomLossMonitor(LossMonitor):
    def __init__(self, per_print_times=1):
        super(CustomLossMonitor, self).__init__(per_print_times = per_print_times)
        self.loss_history = []

    def step_end(self, run_context):
        super(CustomLossMonitor, self).step_end(run_context)
        cb_params = run_context.original_args()
        loss = cb_params.net_outputs
        self.loss_history.append(loss)

def _count_unequal_element(data_expected, data_me, rtol, atol):
    assert data_expected.shape == data_me.shape
    total_count = len(data_expected.flatten())
    error = np.abs(data_expected - data_me)
    greater = np.greater(error, atol + np.abs(data_me) * rtol)
    loss_count = np.count_nonzero(greater)
    assert (loss_count / total_count) < rtol, \
        "\ndata_expected_std:{0}\ndata_me_error:{1}\nloss:{2}". \
            format(data_expected[greater], data_me[greater], error[greater])

def allclose_nparray(data_expected, data_me, rtol, atol, equal_nan=True):
    if np.any(np.isnan(data_expected)):
        assert np.allclose(data_expected, data_me, rtol, atol, equal_nan=equal_nan)
    elif not np.allclose(data_expected, data_me, rtol, atol, equal_nan=equal_nan):
        _count_unequal_element(data_expected, data_me, rtol, atol)
    else:
        assert True

def clean_all_ckpt_files(folder_path):
    if os.path.exists(folder_path):
        for file_name in os.listdir(folder_path):
            if file_name.endswith('.ckpt') or file_name.endswith('.meta'):
                os.remove(os.path.join(folder_path, file_name))

def train_model_lazy_init(net, dataset, ckpt_path):
    optimizer = nn.Momentum(net.trainable_params(), learning_rate=0.1, momentum=0.9)
    loss_fn = nn.MSELoss(reduction='mean')
    ckpt_config = CheckpointConfig(keep_checkpoint_max=1)
    ckpt_callback = ModelCheckpoint(prefix='parallel', directory=ckpt_path,
                                    config=ckpt_config)
    loss_monitor = CustomLossMonitor(per_print_times=1)
    clean_all_ckpt_files(ckpt_path)
    model = Model(network=net, loss_fn=loss_fn, optimizer=optimizer)
    model.build(epoch=2, train_dataset=dataset, sink_mode=False)
    net.init_parameters_data(auto_parallel_mode=True)
    model.train(epoch=2, train_dataset=dataset, dataset_sink_mode=False, callbacks=[loss_monitor ,ckpt_callback])
    return loss_monitor.loss_history

def run_compare_context_autoparallel_lazy_init(strategy):
    rank_id = int(os.environ.get('RANK_ID', -1))
    init(backend_name='hccl')

    # AutoParallel(net)
    ms.set_seed(1)
    parallel_ir_path = "model_parallel_ir/parallel_ir_" + str(strategy)
    context.set_context(mode = ms.GRAPH_MODE, device_target='Ascend', save_graphs = True, save_graphs_path = parallel_ir_path)
    with no_init_parameters():
        net = ParallelNetwork(strategy=strategy)
    parallel_net = AutoParallel(net, parallel_mode="semi_auto")
    parallel_dataset = FakeData(size=32, batch_size=8, image_size=(4, 4), num_classes=10, fakedata_mode=FakeDataInitMode.UniqueInit)
    parallel_ckpt_path = 'parallel_ckpt/parallel_rank_{}_ckpt'.format(rank_id)
    print("the loss when training using AutoParallel(net) is :")
    parallel_loss = train_model_lazy_init(parallel_net, parallel_dataset, parallel_ckpt_path)

    # set_parallel_context    
    ms.set_seed(1)
    context_ir_path = "model_parallel_ir/context_ir_" + str(strategy)
    context.reset_auto_parallel_context()
    context.set_context(mode = ms.GRAPH_MODE, device_target='Ascend', save_graphs = True, save_graphs_path = context_ir_path)
    context.set_auto_parallel_context(parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)
    with no_init_parameters():
        context_net = ParallelNetwork(strategy=strategy)
    context_dataset = FakeData(size=32, batch_size=8, image_size=(4, 4), num_classes=10, fakedata_mode=FakeDataInitMode.UniqueInit)
    context_ckpt_path = 'context_ckpt/context_rank_{}_ckpt'.format(rank_id)
    print("the loss when training using set_auto_parallel_context is :")
    context_loss = train_model_lazy_init(context_net, context_dataset, context_ckpt_path)
    allclose_nparray(np.array(parallel_loss), np.array(context_loss), 0.001, 0.001)

def test_parallel_dp_compare_context_autoparallel_lazy_init():
    strategy = ((8, 1), (1, 1))
    run_compare_context_autoparallel_lazy_init(strategy)

def test_parallel_mp_compare_context_autoparallel_lazy_init():
    strategy = ((1, 1), (1, 2))
    run_compare_context_autoparallel_lazy_init(strategy)





