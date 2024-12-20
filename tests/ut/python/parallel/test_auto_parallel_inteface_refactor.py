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
import ssl
import urllib.request
import numpy as np
from download import download
import mindspore as ms
import mindspore.nn as nn
import mindspore.dataset as ds
import mindspore.dataset.vision as vision
import mindspore.dataset.transforms as transforms
from mindspore import boost, nn, amp, context
from mindspore.common.initializer import Normal
from mindspore.train import Model
from parallel.utils.utils import compile_net
from mindspore.parallel.auto_parallel import AutoParallel
from hccl_test.manage.api import Hccl
from mindspore.communication.management import get_rank, get_group_size

class LeNet5(nn.Cell):
    """
    Lenet network

    Args:
        num_class (int): Number of classes. Default: 10.
        num_channel (int): Number of channels. Default: 1.
        include_top (bool): If includes fc layers. Default: True.

    Returns:
        Tensor, output tensor.

    Examples:
        >>> LeNet5(num_class=10)

    """

    def __init__(self, num_class=10, num_channel=1, include_top=True):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(num_channel, 6, 5, pad_mode='valid')
        self.conv2 = nn.Conv2d(6, 16, 5, pad_mode='valid')
        self.relu = nn.ReLU()
        self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.include_top = include_top
        if self.include_top:
            self.flatten = nn.Flatten()
            self.fc1 = nn.Dense(16 * 5 * 5, 120, weight_init=Normal(0.02))
            self.fc2 = nn.Dense(120, 84, weight_init=Normal(0.02))
            self.fc3 = nn.Dense(84, num_class, weight_init=Normal(0.02))

    def construct(self, x):
        '''
        Forward network.
        '''
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        if not self.include_top:
            return x
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def create_dataset(usage="train", aug=True, batch_size=128, need_download=False):
    '''
    Download, load and preprocess MNIST dataset.

    Args:
        usage (str): Specify the "train" or "test" part of dataset. Default: "train".
        aug (bool): If applies augmentations on dataset. Default: True.
        batch_size(int): Batch the dataset with given batch size. Default: 128.
        need_download (bool): If needs to download source dataset files. Default: True.
    '''
    if need_download:
        # Download the opensource dataset, MNIST.
        ssl._create_default_https_context = ssl._create_unverified_context

        mnist_url = "https://mindspore-website.obs.cn-north-4.myhuaweicloud.com/notebook/datasets/MNIST_Data.zip"
        urllib.request.urlretrieve(mnist_url, 'MNIST_Data.zip')
        download(mnist_url, "./", kind="zip", replace=False)

    if not os.path.exists("MNIST_Data"):
        raise RuntimeError("MNIST dataset file was ruined, set download to True for a new one.")

    # Load MNIST dataset
    mnist_dataset = ds.MnistDataset("MNIST_Data/" + usage)

    if aug:
        # preprocess the dataset
        resize_height, resize_width = 32, 32
        rescale = 1.0 / 255.0
        rescale_nml = 1 / 0.3081
        shift_nml = -1 * 0.1307 / 0.3081

        # define map operations
        resize_op = vision.Resize((resize_height, resize_width))
        rescale_nml_op = vision.Rescale(rescale_nml * rescale, shift_nml)
        type_cast_op = transforms.TypeCast(np.int32)
        hwc2chw_op = vision.HWC2CHW()

        # apply transforms on images
        mnist_dataset = mnist_dataset.map(operations=type_cast_op, input_columns="label")
        mnist_dataset = mnist_dataset.map(operations=resize_op, input_columns="image")
        mnist_dataset = mnist_dataset.map(operations=rescale_nml_op, input_columns="image")
        mnist_dataset = mnist_dataset.map(operations=hwc2chw_op, input_columns="image")

    # batch operation
    mnist_dataset = mnist_dataset.batch(batch_size, drop_remainder=True)

    return mnist_dataset


def test_get_global_rank_boost_old_01():
    """
    Features: test _get_global_rank()
    Description: BoostTrainOneStepCell(TrainOneStepCell)→ __init__→ __init_dim_reduce → _get_global_rank()
    Expectation: compile success
    """
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, global_rank=0)

    # Define the network structure of LeNet5. Refer to
    # # https://gitee.com/mindspore/docs/blob/r2.4.1/docs/mindspore/code/lenet.py
    net = LeNet5()
    loss_fn = nn.SoftmaxCrossEntropyWithLogits(reduction="mean", sparse=True)
    optim = nn.Momentum(net.trainable_params(), learning_rate=0.1, momentum=0.9)

    # Define boost.BoostTrainOneStepCell
    loss_net = nn.WithLossCell(net, loss_fn)
    train_net = boost.BoostTrainOneStepCell(loss_net, optim)
    model = Model(train_net, metrics=None)
    
    # model train
    model.train_network
    model.predict_network
    model.eval_network
    dataset = create_dataset()
    model.train(2, dataset)


def test_get_global_rank_model_old_02():
    """
    Features: test _get_global_rank()
    Description: Model()→__init__→_build_train_network→ build_train_network -> BoostTrainOneStepCell()→__init__→__init_dim_reduce → _get_global_rank()
    Expectation: compile success
    """
    context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, global_rank=0)
    # Define Model(amp.build_train_network)
    network = LeNet5()
    net_loss = nn.SoftmaxCrossEntropyWithLogits(reduction="mean", sparse=True)
    net_opt = nn.Momentum(network.trainable_params(), learning_rate=0.01, momentum=0.9)
    amp_level = "O3"
    boost_level = "O1"
    net = amp.build_train_network(network, net_opt, net_loss, amp_level, boost_level)
    model = Model(net, metrics=None)
    
    # model train    
    model.train_network
    model.predict_network
    model.eval_network
    dataset = create_dataset()
    model.train(2, dataset)


def test_auto_parallel_base_03():
    """
    Features: test AutoParallel(network)
    Description: network = AutoParallel(network), parallel_mode=parallel_mode, network.device_num=8, network.global_rank=0,\
        replace context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, global_rank=0)
    Expectation: compile success
    """
    # Define Model
    network = LeNet5()
    net_loss = nn.SoftmaxCrossEntropyWithLogits(reduction="mean", sparse=True)
    net_opt = nn.Momentum(network.trainable_params(), learning_rate=0.01, momentum=0.9)
    network = AutoParallel(network)
    # print(f"device_num = {network.device_num}")
 
    # model_train
    model = Model(network, loss_fn=net_loss, optimizer=net_opt, metrics=None)
    model.train_network
    model.predict_network
    model.eval_network
    dataset = create_dataset()
    model.train(2, dataset)


def test_auto_parallel_base_04():
    """
    Features: test AutoParallel(network)
    Description: network = AutoParallel(network), parallel_mode=parallel_mode, network.device_num=8, network.global_rank=0,\
        replace context.set_auto_parallel_context(parallel_mode="semi_auto_parallel", device_num=8, global_rank=0)
    Expectation: compile success
    """
    # Hccl for device_num and global_rank
    hccl = Hccl()
    hccl.rank_id = 3
    hccl.rank_size = 32
    print(f"the rank_id is {get_rank()}")
    print(f"the device_num is {get_group_size()}")
    
    # Define Model
    network = LeNet5()
    net_loss = nn.SoftmaxCrossEntropyWithLogits(reduction="mean", sparse=True)
    net_opt = nn.Momentum(network.trainable_params(), learning_rate=0.01, momentum=0.9)
    network = AutoParallel(network)
    # print(f"device_num = {network.device_num}")
 
    # model_train
    model = Model(network, loss_fn=net_loss, optimizer=net_opt, metrics=None)
    model.train_network
    model.predict_network
    model.eval_network
    dataset = create_dataset()
    model.train(2, dataset)
