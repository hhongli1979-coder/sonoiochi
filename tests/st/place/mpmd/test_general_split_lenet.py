# Copyright 2022 Huawei Technologies Co., Ltd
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

import mindspore
import mindspore.context as context
from mindspore import set_seed
from mindspore.train import Accuracy
from mindspore.train import Model, LossMonitor, TimeMonitor
from mindspore.communication.management import init, get_rank
import mindspore.nn as nn

from src.lenet import Net, SemiAutoParallelNet, get_optimizer, get_loss, get_dataset

from src.args import ClusterArgs
cluster_args = ClusterArgs(description="Run test_simple_dynamic_shape case.")
config_file_path = cluster_args.config_file_path
enable_ssl = cluster_args.enable_ssl
client_password = cluster_args.client_password
server_password = cluster_args.server_password
security_ctx = {
    "config_file_path": config_file_path,
    "enable_ssl": enable_ssl,
    "client_password": client_password,
    "server_password": server_password
}
device_target = cluster_args.device_target


set_seed(2)
context.set_context(mode=context.GRAPH_MODE, device_target=device_target, save_graphs=True)

use_origin_pp = False
use_pp = True

def run():
    init()
    context.set_auto_parallel_context(parallel_mode=mindspore.ParallelMode.SEMI_AUTO_PARALLEL)
    if use_pp:
        context.set_auto_parallel_context(pipeline_stages=2, full_batch=True)
    backbone = SemiAutoParallelNet(use_origin_pp, use_pp)
    opt = get_optimizer(backbone)
    criterion = get_loss()
    net_with_loss = nn.WithLossCell(backbone, criterion)
    if use_origin_pp:
        net = nn.PipelineCell(net_with_loss, 2)
    else:
        net = net_with_loss
    model = Model(net, optimizer=opt)
    # model = Model(net, criterion, opt, metrics={"Accuracy": Accuracy()})

    ds_train = get_dataset("/home/workspace/mindspore_dataset/mnist/train")
    model.train(10, ds_train, callbacks=[LossMonitor(), TimeMonitor()], dataset_sink_mode=False)

run()
