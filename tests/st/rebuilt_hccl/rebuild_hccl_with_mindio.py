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
from __future__ import absolute_import
import os
import sys
from functools import wraps
import shutil
import mindspore.context as context
import mindspore.dataset as ds
import mindspore.dataset.transforms as C
import mindspore.dataset.vision as CV
import mindspore.nn as nn
from mindspore.common import dtype as mstype
from mindspore.dataset.vision import Inter
from mindspore.train import Accuracy, TFTRegister
from mindspore.nn.optim.tft_wrapper import OptTFTWrapper
from mindspore.nn.wrap.cell_wrapper import WithLossCell
from mindspore.train import Model, LossMonitor
from mindspore.train.callback import OnRequestExit
from mindspore import context, Tensor, ParameterTuple
from mindspore.common.initializer import TruncatedNormal
from mindspore.communication.management import init
from mindspore.context import ParallelMode
from mindspore.ops import composite as OPC
from mindspore.train.dataset_helper import DatasetHelper
from mindspore.train.serialization import _get_cur_rank_dp

from mindspore import log as logger
from mindspore.parallel._utils import _get_device_num
from mindspore.communication import get_rank, get_group_size
from mindspore._c_expression import _repair_device, _stop_device, _tft_sem_post
from mindspore._c_expression import clean_tdt_channel
from mindspore._c_expression import _get_uce_process_strategy, _get_uce_mem_info
from mindspore._c_expression import CollectiveManager
from mindio_ttp import framework_ttp as tft
from mindspore._c_expression import _rebuild_comm, _finalize_comm
import mindspore as ms
from mindspore import ops
from mindspore.nn.wrap.grad_reducer import DistributedGradReducer
from mindspore.parallel._utils import _get_device_num, _get_gradients_mean, \
    _get_parallel_mode, _get_enable_parallel_optimizer, _is_pynative_parallel

# from mindspore.utils import ms_tft, set_tft_optimizer_replica, ms_train, init_tft
from mindspore.availability.ha_train import TrainPhase, handle_core, ms_handler

DATASET_PATH = "/home/workspace/mindspore_dataset/mnist"

grad_by_list = OPC.GradOperation(get_by_list=True)


def conv(in_channels, out_channels, kernel_size, stride=1, padding=0):
    """weight initial for conv layer"""
    weight = weight_variable()
    return nn.Conv2d(in_channels, out_channels,
                     kernel_size=kernel_size, stride=stride, padding=padding,
                     weight_init=weight, has_bias=False, pad_mode="valid")


def fc_with_initialize(input_channels, out_channels):
    """weight initial for fc layer"""
    weight = weight_variable()
    bias = weight_variable()
    return nn.Dense(input_channels, out_channels, weight, bias)


def weight_variable():
    """weight initial"""
    return TruncatedNormal(0.02)


class LeNet5(nn.Cell):
    def __init__(self, num_class=10, channel=1):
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


class GradWrap(nn.Cell):
    """
    GradWrap definition
    """

    def __init__(self, network):
        super(GradWrap, self).__init__()
        self.network = network
        self.weights = ParameterTuple(filter(lambda x: x.requires_grad, network.get_parameters()))

    def construct(self, x, label):
        weights = self.weights
        return grad_by_list(self.network, weights)(x, label)


def create_dataset(data_path, batch_size=32, repeat_size=1, num_parallel_workers=1):
    """
    create dataset for train or test
    """
    # define dataset
    mnist_ds = ds.MnistDataset(data_path)

    resize_height, resize_width = 32, 32
    rescale = 1.0 / 255.0
    shift = 0.0
    rescale_nml = 1 / 0.3081
    shift_nml = -1 * 0.1307 / 0.3081

    # define map operations
    resize_op = CV.Resize((resize_height, resize_width), interpolation=Inter.LINEAR)  # Bilinear mode
    rescale_nml_op = CV.Rescale(rescale_nml, shift_nml)
    rescale_op = CV.Rescale(rescale, shift)
    hwc2chw_op = CV.HWC2CHW()
    type_cast_op = C.TypeCast(mstype.int32)

    # apply map operations on images
    mnist_ds = mnist_ds.map(operations=type_cast_op, input_columns="label", num_parallel_workers=num_parallel_workers)
    mnist_ds = mnist_ds.map(operations=resize_op, input_columns="image", num_parallel_workers=num_parallel_workers)
    mnist_ds = mnist_ds.map(operations=rescale_op, input_columns="image", num_parallel_workers=num_parallel_workers)
    mnist_ds = mnist_ds.map(operations=rescale_nml_op, input_columns="image", num_parallel_workers=num_parallel_workers)
    mnist_ds = mnist_ds.map(operations=hwc2chw_op, input_columns="image", num_parallel_workers=num_parallel_workers)

    # apply DatasetOps
    buffer_size = 10000
    mnist_ds = mnist_ds.shuffle(buffer_size=buffer_size)  # 10000 as in LeNet train script
    mnist_ds = mnist_ds.batch(batch_size, drop_remainder=True)
    mnist_ds = mnist_ds.repeat(repeat_size)

    return mnist_ds


def process_dataset(dataset, epoch_num, dataset_sink_mode, sink_size=-1):
    dataset_helper = DatasetHelper(dataset, dataset_sink_mode, sink_size, epoch_num)
    return dataset_helper


def create_d():
    dataset = create_dataset(os.path.join(DATASET_PATH, "train"), 32, 1)
    size = 0
    for it in dataset:
        if size > 10:
            break
        print(f"---size:---{len(it)}")
        print(f"---first:{it[0]}")
        print(f"---second:{it[0]}")
        input_data = it["image"]
        input_label = it["label"]
        print(f"-----{input_data}")
        print(f"-----{input_label}")
        size += 1


def main():
    # init
    logger.warning(f"----------------main")
    device_num = 2
    context.set_context(mode=context.PYNATIVE_MODE)
    context.set_auto_parallel_context(parallel_mode=ParallelMode.DATA_PARALLEL, device_num=device_num)
    logger.warning(f"----------------init")
    init()
    # build mode and dataset
    logger.warning(f"----------------pre_train")
    pre_train()


def train_core(*args, **kwargs):
    train_net, loss_func, optimizer, grad_reducer = args[0], args[1], args[2], args[3]
    batch_num = kwargs.get("batch_num")
    initial_epoch = kwargs.get("initial_epoch")
    initial_step = kwargs.get("initial_step")
    data_iterator = kwargs.get("train_dataset")
    global env_flag
    epochs = 100
    tft_env = None
    for epoch in range(initial_epoch, epochs):
        cur_step = 0
        for next_element in data_iterator:
            cur_step += 1
            loss_output = loss_func(next_element[0], next_element[1])

            grads = train_net(*next_element)
            grads = grad_reducer(grads)
            if tft_env is not None:
                optimizer(grads)
            else:
                optimizer(grads)
            if cur_step % 20 == 0:
                logger.warning(f"======epoch: {epoch + 1}----step in epoch :{cur_step}---loss:{loss_output.asnumpy()}")


def pre_train():
    logger.warning(f"----------------build model")

    network = LeNet5(10)
    data_set = create_dataset(os.path.join(DATASET_PATH, "train"), 32, 1, 2)
    net_loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")
    weights = ParameterTuple(filter(lambda x: x.requires_grad, network.get_parameters()))
    net_opt = nn.Momentum(weights, 0.01, 0.9)
    optimizer_wrapper = net_opt  # nn.OptTFTWrapper(net_opt)
    # optimizer_wrapper = nn.OptTFTWrapper(net_opt)

    net_with_criterion = WithLossCell(network, net_loss)
    net_with_criterion.set_grad()
    train_network = GradWrap(net_with_criterion)
    train_network.set_train()
    epochs = 100
    dataset_helper = process_dataset(data_set, epochs, False)
    tft_env = os.getenv("MS_ENABLE_TFT")  # TODO(liubuyu) change env to config

    mean = _get_gradients_mean()
    degree = _get_device_num()
    from mindspore.communication.management import GlobalComm
    group = GlobalComm.WORLD_COMM_GROUP
    grad_reducer = DistributedGradReducer(optimizer_wrapper.parameters, mean, degree, group=group)

    logger.warning(f"----------------ms_train")

    kwargs = {
        "controller_ip": "127.0.0.1",
        "controller_port": 12306,
        "ckpt_save_path": "./final_ckpt",
        "train_dataset": dataset_helper,
        "batch_num": 32,
        "initial_epoch": 0,
        "initial_step": 1,
        "train_core": train_core
    }
    if tft_env:
        ms_handler.init(**kwargs)
        handle_core(train_network, net_with_criterion, optimizer_wrapper, grad_reducer, **kwargs)
    else:
        train_core(train_network, net_with_criterion, optimizer_wrapper, grad_reducer, **kwargs)


if __name__ == "__main__":
    main()
