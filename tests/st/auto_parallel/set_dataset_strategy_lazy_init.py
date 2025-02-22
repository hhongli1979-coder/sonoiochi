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
import mindspore as ms
import numpy as np
from mindspore.communication.management import init
from mindspore.communication import init
from mindspore import context
from mindspore.context import ParallelMode
from mindspore.nn.utils import no_init_parameters
from mindspore.parallel.auto_parallel import AutoParallel
from .model_parallel_lazy_init import FakeData, FakeDataInitMode, ParallelNetwork
from .model_parallel_lazy_init import train_model_lazy_init, allclose_nparray

def run_compare_context_autoparallel_dataset_strategy_lazy_init(strategy, dataset_strategy = "data_parallel"):
    rank_id = int(os.environ.get('RANK_ID', -1))
    init(backend_name='hccl')

    # AutoParallel(net)
    ms.set_seed(1)
    parallel_ir_path = "data_strategy_ir/parallel_ir_" + str(dataset_strategy)
    context.set_context(mode = ms.GRAPH_MODE, device_target='Ascend', save_graphs = True, save_graphs_path = parallel_ir_path)
    with no_init_parameters():
        net = ParallelNetwork(strategy=strategy)
    parallel_net = AutoParallel(net, parallel_mode="semi_auto")
    parallel_net.dataset_strategy(dataset_strategy)
    parallel_dataset = FakeData(size=32, batch_size=8, image_size=(4, 4), num_classes=10, fakedata_mode=FakeDataInitMode.UniqueInit)
    parallel_ckpt_path = 'parallel_ckpt/parallel_rank_{}_ckpt'.format(rank_id)
    print("the loss when training using AutoParallel(net) is :")
    parallel_loss = train_model_lazy_init(parallel_net, parallel_dataset, parallel_ckpt_path)

    # set_parallel_context    
    context_ir_path = "data_strategy_ir/context_ir_" + str(dataset_strategy)
    ms.set_seed(1)
    context.reset_auto_parallel_context()
    context.set_context(mode = ms.GRAPH_MODE, device_target='Ascend', save_graphs = True, save_graphs_path = context_ir_path)
    context.set_auto_parallel_context(parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL, dataset_strategy=dataset_strategy)
    with no_init_parameters():
        context_net = ParallelNetwork(strategy=strategy)
    context_dataset = FakeData(size=32, batch_size=8, image_size=(4, 4), num_classes=10, fakedata_mode=FakeDataInitMode.UniqueInit)
    context_ckpt_path = 'context_ckpt/context_rank_{}_ckpt'.format(rank_id)
    print("the loss when training using set_auto_parallel_context is :")
    context_loss = train_model_lazy_init(context_net, context_dataset, context_ckpt_path)
    allclose_nparray(np.array(parallel_loss), np.array(context_loss), 0.001, 0.001)

def test_dataset_strategy_default_lazy_init():
    strategy = ((1, 1), (1, 2))
    run_compare_context_autoparallel_dataset_strategy_lazy_init(strategy, dataset_strategy="data_parallel")

def test_dataset_strategy_fullbatch_lazy_init():
    strategy = ((1, 1), (1, 2))
    run_compare_context_autoparallel_dataset_strategy_lazy_init(strategy, dataset_strategy="full_batch")

def test_dataset_strategy_2_1_1_2_1_lazy_init():
    strategy = ((1, 1), (1, 2))
    dataset_strategy = ((2, 1, 1),(2, 1))
    run_compare_context_autoparallel_dataset_strategy_lazy_init(strategy, dataset_strategy)