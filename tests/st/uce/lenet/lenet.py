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
"""LeNet."""
import os
import sys
import numpy as np
import mindspore.nn as nn
from mindspore.common.initializer import Normal
from mindspore import context, ops
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor
from mindspore.train import Model, TFTRegister, Callback
from mindspore.train.metrics import Accuracy
from mindspore.common import set_seed

import mindspore.dataset as ds
import mindspore.dataset.vision as CV
import mindspore.dataset.transforms as C
from mindspore.dataset.vision import Inter
from mindspore.common import dtype as mstype
from mindspore.communication import init, get_rank, get_group_size
import mindspore as ms

np.random.seed(1)
set_seed(1)
context.set_context(deterministic='ON')

if os.environ.get('DISTRIBUTE_TRAIN', '') == "1":
    ms.set_auto_parallel_context(parallel_mode=ms.ParallelMode.DATA_PARALLEL, gradients_mean=True)
    init()

"""
Produce the dataset
"""

def create_dataset(data_path, batch_size=32, num_parallel_workers=1):
    """
    create dataset for train or test
    """
    # define dataset
    mnist_ds = ds.MnistDataset(data_path, shuffle=False, num_parallel_workers=num_parallel_workers)

    resize_height, resize_width = 32, 32
    rescale = 1.0 / 255.0
    rescale_nml = 1 / 0.3081
    shift_nml = -1 * 0.1307 / 0.3081

    # define map operations
    resize_op = CV.Resize((resize_height, resize_width), interpolation=Inter.LINEAR)  # Bilinear mode
    rescale_nml_op = CV.Rescale(rescale_nml * rescale, shift_nml)
    type_cast_op = C.TypeCast(mstype.int32)
    hwc2chw_op = CV.HWC2CHW()

    # apply map operations on images
    mnist_ds = mnist_ds.map(operations=type_cast_op, input_columns="label", num_parallel_workers=num_parallel_workers)
    mnist_ds = mnist_ds.map(operations=resize_op, input_columns="image", num_parallel_workers=num_parallel_workers)
    mnist_ds = mnist_ds.map(operations=rescale_nml_op, input_columns="image", num_parallel_workers=num_parallel_workers)
    mnist_ds = mnist_ds.map(operations=hwc2chw_op, input_columns="image", num_parallel_workers=num_parallel_workers)

    # apply DatasetOps
    mnist_ds = mnist_ds.batch(batch_size, drop_remainder=True)

    return mnist_ds


class LeNet5(nn.Cell):
    """
    Lenet network

    Args:
        num_class (int): Number of classes. Default: 10.
        num_channel (int): Number of channels. Default: 1.

    Returns:
        Tensor, output tensor
    Examples:
        >>> LeNet(num_class=10)

    """
    def __init__(self, num_class=10, num_channel=1, include_top=True):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(num_channel, 6, 5, pad_mode='valid')
        self.conv2 = nn.Conv2d(6, 16, 5, pad_mode='valid')
        self.relu = nn.ReLU()
        self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.include_top = include_top
        self.flatten = nn.Flatten()
        self.fc1 = nn.Dense(16 * 5 * 5, 120, weight_init=Normal(0.02))
        self.fc2 = nn.Dense(120, 84, weight_init=Normal(0.02))
        self.fc3 = nn.Dense(84, num_class, weight_init=Normal(0.02))
        # operator and parameter for injecting fault
        # self.eod_mask = ops.auto_generate.GenerateEodMaskV2()
        self.eod_mask = ops.auto_generate.InsertGemV2InBackward()
        self.cur_step = ms.Parameter(ms.Tensor(-1, ms.int64), requires_grad=False)
        rank_id = os.environ['RANK_ID']
        print(f'rank id of process {os.getpid()} is {rank_id}')
        if rank_id == '1':
            self.flip_mode = 'bitflip_designed' # bitflip, bitflip_designed, multiply, multiply_max
        else:
            self.flip_mode = 'multiply' # bitflip, bitflip_designed, multiply, multiply_max


    def construct(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        # ====== begin ====== inject eod_mask
        ele_pos = ms.Tensor(0, ms.int64)
        seed = ms.Tensor(0, ms.int64)
        offset = ms.Tensor(0, ms.int64)
        start = 0
        steps = [5]
        error_mode = 'cycle'    # cycle, specific
        multiply_factor = 1.0
        bit_pos = 0
        flip_probability = 0.0
        # GenerateEodMaskV2()(input=<Tensor>, ele_pos=<Tensor>, cur_step=<Tensor>, seed=<Tensor>
        #   , offset=<Tensor>, start=<int>, steps=<int, list of int, tuple of int>, error_mode=<string>
        #   , flip_mode=<string>, multiply_factor=<float>, bit_pos=<int>, flip_probability=<float>)
        self.cur_step = self.cur_step + 1
        x = self.eod_mask(x, ele_pos, self.cur_step, seed, offset, start, steps, error_mode, self.flip_mode,
                          multiply_factor, bit_pos, flip_probability)
        # ====== *end* ====== inject eod_mask
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class PrintWeightInfo(Callback):
    def step_end(self, run_context):
        cb_params = run_context.original_args()
        print("@@@@@@@@@@@@ step_num:", cb_params.cur_step_num, flush=True)
        for param in cb_params.network.trainable_params():
            print(f'param: {param.name} dtype: {param.asnumpy().dtype} shape: {param.asnumpy().shape} l2norm: {np.linalg.norm(param.asnumpy())}', flush=True)


def train_lenet(dataset_path):
    ds_train = create_dataset(dataset_path, 32, 2)
    if ds_train.get_dataset_size() == 0:
        raise ValueError("Please check dataset size > 0 and batch_size <= dataset size")

    network = LeNet5(10)
    net_loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")
    net_opt = nn.Momentum(network.trainable_params(), 0.01, 0.9)
    cbs = []
    if os.environ.get('MS_ENABLE_TFT', '').find('UCE:1') >= 0:
        net_opt = nn.OptTFTWrapper(net_opt)
        tft_cb = TFTRegister(0, "127.0.0.1", 30051, "./ttp_checkpoints/")
        cbs.append(tft_cb)
    cbs.append(LossMonitor())
    cbs.append(PrintWeightInfo())
    # time_cb = TimeMonitor(data_size=ds_train.get_dataset_size())
    # config_ck = CheckpointConfig(save_checkpoint_steps=config.save_checkpoint_steps,
    #                              keep_checkpoint_max=config.keep_checkpoint_max)
    # ckpoint_cb = ModelCheckpoint(prefix="checkpoint_lenet", directory=config.ckpt_path, config=config_ck)

    # if device_target != "Ascend":
    #     if device_target == "GPU":
    #         context.set_context(enable_graph_kernel=True)
    #     model = Model(network, net_loss, net_opt, metrics={"Accuracy": Accuracy()})
    # else:
    #     model = Model(network, net_loss, net_opt, metrics={"Accuracy": Accuracy()}, amp_level="O2")
    model = Model(network, net_loss, net_opt, metrics={"Accuracy": Accuracy()})

    print("============== Starting Training ==============")
    # model.train(10, ds_train, callbacks=[time_cb, ckpoint_cb, LossMonitor()], dataset_sink_mode=True)
    
    model.train(10, ds_train, callbacks=cbs, dataset_sink_mode=True, sink_size=1)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f'Usage: {sys.argv[0]} dataset_path')
        sys.exit(1)
    exec_mode = ms.PYNATIVE_MODE if os.environ.get('EXEC_MODE', 'GRAPH') == 'PYNATIVE' else ms.GRAPH_MODE
    context.set_context(mode=exec_mode)
    print(f'@@@@@@@@@@@@ exec_mode = {context.get_context("mode")}')
    # context.set_context(device_target='Ascend')
    dataset_path = sys.argv[1]
    train_lenet(dataset_path)
