# Copyright 2021 Huawei Technologies Co., Ltd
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
import ast
import argparse
import numpy as np

import mindspore.context as context
import mindspore.nn as nn
from mindspore.common.initializer import TruncatedNormal
from mindspore import Tensor
from mindspore.nn import TrainOneStepCell, WithLossCell
from mindspore.train.serialization import export

parser = argparse.ArgumentParser(description="test_fl_lenet")
parser.add_argument("--device_target", type=str, default="GPU")
parser.add_argument("--server_mode", type=str, default="FEDERATED_LEARNING")
parser.add_argument("--ms_role", type=str, default="MS_WORKER")
parser.add_argument("--worker_num", type=int, default=0)
parser.add_argument("--server_num", type=int, default=1)
parser.add_argument("--scheduler_ip", type=str, default="127.0.0.1")
parser.add_argument("--scheduler_port", type=int, default=8113)
parser.add_argument("--fl_server_port", type=int, default=6666)
parser.add_argument("--start_fl_job_cnt", type=int, default=1)
parser.add_argument("--fl_name", type=str, default="Lenet")
parser.add_argument("--iteration_num", type=int, default=25)
parser.add_argument("--epoch_num", type=int, default=20)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--enable_fl_secure", type=ast.literal_eval, default=False)
parser.add_argument("--cipher_t", type=int, default=3)
parser.add_argument("--cipher_client_num", type=int, default=1)
parser.add_argument("--share_client_ratio", type=float, default=1.0)
parser.add_argument("--use_async_fed_avg", type=ast.literal_eval, default=True)
parser.add_argument("--async_fed_avg_alpha", type=float, default=1.0)

args, _ = parser.parse_known_args()
device_target = args.device_target
server_mode = args.server_mode
ms_role = args.ms_role
worker_num = args.worker_num
server_num = args.server_num
scheduler_ip = args.scheduler_ip
scheduler_port = args.scheduler_port
fl_server_port = args.fl_server_port
start_fl_job_cnt = args.start_fl_job_cnt
fl_name = args.fl_name
iteration_num = args.iteration_num
epoch_num = args.epoch_num
batch_size = args.batch_size
enable_fl_secure = args.enable_fl_secure
cipher_t = args.cipher_t
cipher_client_num = args.cipher_client_num
share_client_ratio = args.share_client_ratio
use_async_fed_avg = args.use_async_fed_avg
async_fed_avg_alpha = args.async_fed_avg_alpha

ctx = {
    "enable_ps"             :True,
    "server_mode"           :server_mode,
    "ms_role"               :ms_role,
    "worker_num"            :worker_num,
    "server_num"            :server_num,
    "scheduler_ip"          :scheduler_ip,
    "scheduler_port"        :scheduler_port,
    "fl_server_port"        :fl_server_port,
    "start_fl_job_cnt"      :start_fl_job_cnt,
    "fl_name"               :fl_name,
    "iteration_num"         :iteration_num,
    "epoch_num"             :epoch_num,
    "batch_size"            :batch_size,
    "enable_fl_secure"      :enable_fl_secure,
    "cipher_t"              :cipher_t,
    "cipher_client_num"     :cipher_client_num,
    "share_client_ratio"    :share_client_ratio,
    "use_async_fed_avg"     :use_async_fed_avg,
    "async_fed_avg_alpha"   :async_fed_avg_alpha,
}

context.set_context(mode=context.GRAPH_MODE, device_target=device_target, save_graphs=False)
context.set_ps_context(**ctx)


def conv(in_channels, out_channels, kernel_size, stride=1, padding=0):
    """weight initial for conv layer"""
    weight = weight_variable()
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        weight_init=weight,
        has_bias=False,
        pad_mode="valid",
    )


def fc_with_initialize(input_channels, out_channels):
    """weight initial for fc layer"""
    weight = weight_variable()
    bias = weight_variable()
    return nn.Dense(input_channels, out_channels, weight, bias)


def weight_variable():
    """weight initial"""
    return TruncatedNormal(0.02)


class LeNet5(nn.Cell):
    def __init__(self, num_class=10, channel=3):
        super(LeNet5, self).__init__()
        self.num_class = num_class
        self.conv1 = conv(channel, 6, 5)
        self.conv2 = conv(6, 16, 5)
        self.fc1 = fc_with_initialize(16 * 5 * 5, 120)
        self.fc2 = fc_with_initialize(120, 84)
        self.fc3 = fc_with_initialize(84, self.num_class)
        self.relu = nn.ReLU()
        self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()

    def construct(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x


if __name__ == "__main__":
    epoch = 5
    np.random.seed(0)
    network = LeNet5(62)
    criterion = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")
    net_opt = nn.Momentum(network.trainable_params(), 0.01, 0.9)
    net_with_criterion = WithLossCell(network, criterion)
    train_network = TrainOneStepCell(net_with_criterion, net_opt)
    train_network.set_train()
    losses = []

    for _ in range(epoch):
        data = Tensor(np.random.rand(32, 3, 32, 32).astype(np.float32))
        label = Tensor(np.random.randint(0, 61, (32)).astype(np.int32))
        loss = train_network(data, label).asnumpy()
        losses.append(loss)
    print(losses)
