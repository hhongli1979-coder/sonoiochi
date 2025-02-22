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
import numpy as np
import mindspore as ms
from mindspore.communication.management import init
from mindspore import nn, context
from mindspore.context import ParallelMode
from mindspore.nn.utils import no_init_parameters
from mindspore.parallel.auto_parallel import AutoParallel
from mindspore.train import Model
from mindspore.parallel.checkpoint_transform import set_op_strategy_config
from .model_parallel_lazy_init import FakeData, FakeDataInitMode, ParallelNetwork
from .model_parallel_lazy_init import train_model_lazy_init, allclose_nparray
from .model_parallel_lazy_init import allclose_nparray


from .model_parallel_lazy_init import FakeData, FakeDataInitMode, ParallelNetwork, CustomLossMonitor

def run_compare_context_autoparallel(strategy = None, search_mode = "recursive_programming"):
    init(backend_name='hccl')
    rank_id = int(os.environ.get('RANK_ID', -1))

    # AutoParallel(net)
    ms.set_seed(1)
    parallel_ir_path = "auto_parallel_ir_lazy_init/parallel_ir_" + str(search_mode)
    context.set_context(mode = ms.GRAPH_MODE, device_target='Ascend', save_graphs = True, save_graphs_path = parallel_ir_path)
    with no_init_parameters():
        net = ParallelNetwork(strategy=strategy)
    parallel_net = AutoParallel(net, parallel_mode=search_mode)
    parallel_dataset = FakeData(size=32, batch_size=8, image_size=(4, 4), num_classes=10, fakedata_mode=FakeDataInitMode.UniqueInit)
    parallel_ckpt_path = 'parallel_ckpt_lazy_init/parallel_rank_{}_ckpt'.format(rank_id)
    print("the loss when training using AutoParallel(net) is :")
    parallel_loss = train_model_lazy_init(parallel_net, parallel_dataset, parallel_ckpt_path)

    # set_parallel_context
    context_ir_path = "auto_parallel_ir_lazy_init/context_ir_" + str(search_mode)    
    ms.set_seed(1)
    context.reset_auto_parallel_context()
    context.set_context(mode = ms.GRAPH_MODE, device_target='Ascend', save_graphs = True, save_graphs_path = context_ir_path)
    context.set_auto_parallel_context(parallel_mode=ParallelMode.AUTO_PARALLEL, search_mode = search_mode)
    with no_init_parameters():
        context_net = ParallelNetwork(strategy=strategy)
    context_dataset = FakeData(size=32, batch_size=8, image_size=(4, 4), num_classes=10, fakedata_mode=FakeDataInitMode.UniqueInit)
    context_ckpt_path = 'context_ckpt_lazy_init/context_rank_{}_ckpt'.format(rank_id)
    print("the loss when training using set_auto_parallel_context is :")
    context_loss = train_model_lazy_init(context_net, context_dataset, context_ckpt_path)
    allclose_nparray(np.array(parallel_loss), np.array(context_loss), 0.001, 0.001)


def autoparallel_model_train(strategy, search_mode, strategy_file = ""):
    # AutoParallel(cell)
    dataset = FakeData(size=32, batch_size=8, image_size=(4, 4), num_classes=10, fakedata_mode=FakeDataInitMode.UniqueInit)
    parallel_ir_path =  "auto_parallel_ir/parallel_ir_" + str(search_mode) + "_" + str(strategy_file) 
    context.set_context(mode = ms.GRAPH_MODE, device_target='Ascend', save_graphs = True, save_graphs_path = parallel_ir_path)
    with no_init_parameters():
        net = ParallelNetwork(strategy=strategy)
    parallel_net = AutoParallel(net, parallel_mode=search_mode)
    if strategy_file != "":
        parallel_net.save_operator_strategy_file(os.path.join(os.path.dirname(__file__) + "/auto_paralell_strategy_json/parallel_json/" + strategy_file))
    optimizer = nn.Momentum(net.trainable_params(), learning_rate=0.1, momentum=0.9)
    loss_fn = nn.MSELoss(reduction='mean')
    loss_monitor = CustomLossMonitor(per_print_times=1)
    model = Model(network=parallel_net, loss_fn=loss_fn, optimizer=optimizer)
    model.build(epoch=2, train_dataset=dataset, sink_mode=False)
    net.init_parameters_data(auto_parallel_mode=True)
    model.train(epoch=2, train_dataset=dataset, dataset_sink_mode=False, callbacks=[loss_monitor])
    return loss_monitor.loss_history


def context_model_train(strategy, search_mode, strategy_file = ""):
    dataset = FakeData(size=32, batch_size=8, image_size=(4, 4), num_classes=10, fakedata_mode=FakeDataInitMode.UniqueInit)
    ir_path = "auto_parallel_ir/context_ir_" + str(search_mode) + "_" + str(strategy_file)
    context.set_context(mode = ms.GRAPH_MODE, device_target='Ascend', save_graphs = True, save_graphs_path = ir_path)
    if strategy_file != "":
        set_op_strategy_config(mode="SAVE", path=os.path.join(os.path.dirname(__file__) + "/auto_paralell_strategy_json/context_json/" + strategy_file))
    context.set_auto_parallel_context(parallel_mode=ParallelMode.AUTO_PARALLEL, search_mode = search_mode)    
    net = ParallelNetwork(strategy=strategy)
    loss_fn = nn.MSELoss(reduction='mean')
    optimizer = nn.Momentum(net.trainable_params(), learning_rate=0.1, momentum=0.9)    
    loss_monitor = CustomLossMonitor(per_print_times=1)
    model = Model(network=net, loss_fn=loss_fn, optimizer=optimizer)
    model.train(epoch=2, train_dataset=dataset, dataset_sink_mode=False, callbacks=[loss_monitor])
    return loss_monitor.loss_history

def run_compare_example(strategy = None, search_mode = "recursive_programming", strategy_file = ""):
    init(backend_name='hccl')
    ms.set_seed(1)
    print("the loss when training using AutoParallel(cell) is :")
    parallel_loss = autoparallel_model_train(strategy, search_mode, strategy_file=strategy_file)

    context.reset_auto_parallel_context()
    print("the loss when training using set_auto_parallel_context is :")
    context_loss = context_model_train(strategy, search_mode, strategy_file=strategy_file)
    allclose_nparray(np.array(parallel_loss), np.array(context_loss), 0.001, 0.001)

def test_parallel_mp_compare_context_autoparallel_sharding_propagation():
    strategy = ((1, 1), (1, 2))
    run_compare_context_autoparallel(strategy, search_mode = "sharding_propagation")

def test_auto_parallel_save_oprator_strategy_file():
    strategy = ((1, 1), (1, 2))
    search_mode = "sharding_propagation"
    run_compare_example(strategy, search_mode, strategy_file="op_strategy.json")

def test_parallel_mp_compare_context_autoparallel_recursive_programming():    
    run_compare_context_autoparallel(search_mode = "recursive_programming")
