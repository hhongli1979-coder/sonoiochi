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
import mindspore as ms
from mindspore.train import Model, CheckpointConfig, ModelCheckpoint
from mindspore.communication.management import init
from mindspore.communication import init
from mindspore import context
from mindspore import nn
from mindspore.context import ParallelMode
from mindspore.parallel.auto_parallel import AutoParallel
from mindspore.nn.utils import no_init_parameters
from .model_parallel_lazy_init import FakeData, FakeDataInitMode, ParallelNetwork, CustomLossMonitor
from .model_parallel_lazy_init import allclose_nparray, clean_all_ckpt_files


def autoparallel_functional_programming(strategy):
    dataset = FakeData(size=32, batch_size=8, image_size=(4, 4), num_classes=10, fakedata_mode=FakeDataInitMode.UniqueInit)
    ir_path = "model_parallel_functional_programming_ir/parallel_ir_" + str(strategy)
    context.set_context(mode = ms.GRAPH_MODE, device_target='Ascend', save_graphs = True, save_graphs_path = ir_path)
    with no_init_parameters():
        net = ParallelNetwork(strategy=strategy)

    loss_fn = nn.MSELoss(reduction='mean')
    optimizer = nn.Momentum(net.trainable_params(), learning_rate=0.1, momentum=0.9)    

    def forward_fn(data, target):
        logits = net(data)
        loss = loss_fn(logits, target)
        return loss
    
    grad_fn = ms.value_and_grad(forward_fn, None, net.trainable_params())

    @ms.jit
    def train_one_step(inputs, targets):
        loss_value, grads = grad_fn(inputs, targets)
        optimizer(grads)
        return loss_value

    parallel_net = AutoParallel(train_one_step, parallel_mode="semi_auto")


    loss_history = []
    for epoch in range(1,3):
        iter = 0
        for input_x, label in dataset:
            parallel_net.compile(input_x, label)
            net.init_parameters_data(auto_parallel_mode=True)
            optimizer.init_parameters_data(auto_parallel_mode=True)
            loss = parallel_net(input_x, label)
            print("epoch: " + str(epoch) + " step: " + str(iter) + " loss: " + str(loss))
            loss_history.append(loss)
            iter += 1            
    return loss_history
    

def context_functional_programming(strategy):
    dataset = FakeData(size=32, batch_size=8, image_size=(4, 4), num_classes=10, fakedata_mode=FakeDataInitMode.UniqueInit)
    ir_path = "model_parallel_functional_programming_ir/context_ir_" + str(strategy)
    context.set_context(mode = ms.GRAPH_MODE, device_target='Ascend', save_graphs = True, save_graphs_path = ir_path)
    context.set_auto_parallel_context(parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)
    
    net = ParallelNetwork(strategy=strategy)

    loss_fn = nn.MSELoss(reduction='mean')
    optimizer = nn.Momentum(net.trainable_params(), learning_rate=0.1, momentum=0.9)    

    def forward_fn(data, target):
        logits = net(data)
        loss = loss_fn(logits, target)
        return loss
    
    grad_fn = ms.value_and_grad(forward_fn, None, net.trainable_params())

    @ms.jit
    def train_one_step(inputs, targets):
        loss_value, grads = grad_fn(inputs, targets)
        optimizer(grads)
        return loss_value
    

    loss_history = []
    for epoch in range(1,3):
        iter = 0
        for input_x, label in dataset:
            loss = train_one_step(input_x, label)
            print("epoch: " + str(epoch) + " step: " + str(iter) + " loss: " + str(loss))
            loss_history.append(loss)
            iter += 1                            
    return loss_history


def context_model_train(strategy):
    rank_id = int(os.environ.get('RANK_ID', -1))
    dataset = FakeData(size=32, batch_size=8, image_size=(4, 4), num_classes=10, fakedata_mode=FakeDataInitMode.UniqueInit)
    ir_path = "model_parallel_functional_programming_ir/context_ir_" + str(strategy)
    context.set_context(mode = ms.GRAPH_MODE, device_target='Ascend', save_graphs = True, save_graphs_path = ir_path)
    context.set_auto_parallel_context(parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)    
    net = ParallelNetwork(strategy=strategy)
    loss_fn = nn.MSELoss(reduction='mean')
    optimizer = nn.Momentum(net.trainable_params(), learning_rate=0.1, momentum=0.9)    

    ckpt_path = 'context_ckpt/context_rank_{}_ckpt'.format(rank_id)
    ckpt_config = CheckpointConfig(keep_checkpoint_max=1)
    ckpt_callback = ModelCheckpoint(prefix='parallel', directory=ckpt_path,
                                    config=ckpt_config)
    loss_monitor = CustomLossMonitor(per_print_times=1)
    clean_all_ckpt_files(ckpt_path)
    model = Model(network=net, loss_fn=loss_fn, optimizer=optimizer)
    model.train(epoch=2, train_dataset=dataset, dataset_sink_mode=False, callbacks=[loss_monitor ,ckpt_callback])
    return loss_monitor.loss_history


def run_compare_context_autoparallel_functional_programming(strategy):
    init(backend_name='hccl')
    # AutoParallel(net)
    ms.set_seed(1)
    print("the loss when training using AutoParallel(net) is :")
    parallel_loss = autoparallel_functional_programming(strategy)

    # set_parallel_context    
    context.reset_auto_parallel_context()
    print("the loss when training using set_auto_parallel_context is :")
    context_loss = context_model_train(strategy)

    allclose_nparray(np.array(parallel_loss), np.array(context_loss), 0.001, 0.001)


def test_parallel_dp_compare_context_autoparallel_functional_programming():
    strategy = ((8, 1), (1, 1))
    run_compare_context_autoparallel_functional_programming(strategy)


def test_parallel_mp_compare_context_autoparallel_functional_programming():
    strategy = ((1, 1), (1, 2))
    run_compare_context_autoparallel_functional_programming(strategy)





