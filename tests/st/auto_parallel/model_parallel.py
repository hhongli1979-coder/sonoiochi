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
import copy
import numpy as np
import mindspore.nn as nn
import mindspore as ms
import mindspore.dataset as ds
from mindspore.communication.management import init
from mindspore import ops
from mindspore.train.serialization import load_param_into_net
from mindspore.train.serialization import load_checkpoint
from mindspore.train import CheckpointConfig
from mindspore.train import ModelCheckpoint
from mindspore.train import LossMonitor

from mindspore.train import Model
from mindspore import Tensor
from mindspore import nn, ops
from mindspore.communication import init
from mindspore.common.initializer import initializer
from mindspore import context
from mindspore.context import ParallelMode
from mindspore.dataset import GeneratorDataset
from mindspore.parallel.auto_parallel import AutoParallel
from mindspore.communication.management import get_rank
from mindspore.communication.management import get_group_size

context.set_context(mode=context.GRAPH_MODE, device_target='Ascend')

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


class FakeDataInitMode:
    RandomInit = 0
    OnesInit = 1
    UniqueInit = 2
    ZerosInit = 3

class FakeData:
    def __init__(self, size=1024, batch_size=32, image_size=(3, 224, 224),
                 num_classes=10, random_offset=0, use_parallel=False,
                 fakedata_mode=FakeDataInitMode.RandomInit):
        self.size = size
        self.rank_batch_size = batch_size
        self.total_batch_size = self.rank_batch_size
        self.random_offset = random_offset
        self.image_size = image_size
        self.num_classes = num_classes
        self.rank_size = 1
        self.rank_id = 0
        self.batch_index = 0
        self.image_data_type = np.float32
        self.label_data_type = np.float32
        self.is_onehot = True
        self.fakedata_mode = fakedata_mode

        if use_parallel:
            init(backend_name='hccl')
            self.rank_size = get_group_size()
            self.rank_id = get_rank()

        self.total_batch_size = self.rank_batch_size * self.rank_size

        assert (self.size % self.total_batch_size) == 0

        self.total_batch_data_size = (self.rank_size, self.rank_batch_size) + image_size

    def get_dataset_size(self):
        return int(self.size / self.total_batch_size)

    def get_repeat_count(self):
        return 1

    def set_image_data_type(self, data_type):
        self.image_data_type = data_type

    def set_label_data_type(self, data_type):
        self.label_data_type = data_type

    def set_label_onehot(self, is_onehot=True):
        self.is_onehot = is_onehot

    def create_tuple_iterator(self, num_epochs=-1, do_copy=True):
        _ = num_epochs
        return self

    def __getitem__(self, batch_index):
        if batch_index * self.total_batch_size >= len(self):
            raise IndexError("{} index out of range".format(self.__class__.__name__))
        rng_state = np.random.get_state()
        np.random.seed(batch_index + self.random_offset)
        if self.fakedata_mode == FakeDataInitMode.OnesInit:
            img = np.ones(self.total_batch_data_size)
        elif self.fakedata_mode == FakeDataInitMode.ZerosInit:
            img = np.zeros(self.total_batch_data_size)
        elif self.fakedata_mode == FakeDataInitMode.UniqueInit:
            total_size = 1
            for i in self.total_batch_data_size:
                total_size = total_size * i
            img = np.reshape(np.arange(total_size) * 0.001, self.total_batch_data_size)
        else:
            img = np.random.randn(*self.total_batch_data_size)

        np.random.set_state(rng_state)
        img = img[self.rank_id]
        img_ret = img.astype(self.image_data_type)

        total_size = self.rank_batch_size * self.num_classes
        target = np.reshape(np.arange(total_size)*0.001, (self.rank_batch_size, self.num_classes))
        return Tensor(img_ret), Tensor(target, dtype=ms.float32)

    def __len__(self):
        return self.size

    def __iter__(self):
        self.batch_index = 0
        return self

    def reset(self):
        self.batch_index = 0

    def __next__(self):
        if self.batch_index * self.total_batch_size < len(self):
            data = self[self.batch_index]
            self.batch_index += 1
            return data
        raise StopIteration


class ParallelNetwork(nn.Cell):
    """ParallelNetwork"""
    def __init__(self):
        super().__init__()
        self.flatten = ops.Flatten()
        self.fc1_weight = ms.Parameter(Tensor(np.full([4*4, 10], 0.01, np.float32)), name = "fc1")
        # self.fc2_weight = ms.Parameter(Tensor(np.full([512, 512], 0.01, np.float32)), name = "fc2")
        # self.fc3_weight = ms.Parameter(Tensor(np.full([512, 10], 0.01, np.float32)), name = "fc3")

        self.matmul1 = ops.MatMul().shard(((8, 1), (1, 1)))
        self.relu1 = ops.ReLU()
        # self.matmul2 = ops.MatMul()
        # self.relu2 = ops.ReLU()
        # self.matmul3 = ops.MatMul()

        # self.matmul1 = ops.MatMul().shard(((2, 4), (4, 1)))
        # self.relu1 = ops.ReLU().shard(((4, 1),))
        # self.matmul2 = ops.MatMul().shard(((1, 8), (8, 1)))
        # self.relu2 = ops.ReLU().shard(((8, 1),))
        # self.matmul3 = ops.MatMul()

    def construct(self, x):
        x = self.flatten(x)
        x = self.matmul1(x, self.fc1_weight)
        x = self.relu1(x)
        return x
    
        #logits = self.matmul3(x, self.fc3_weight)
        
        # x = self.matmul2(x, self.fc2_weight)
        # x = self.relu2(x)
        # logits = self.matmul3(x, self.fc3_weight)
        #return logits

def clean_all_ckpt_files(folder_path):
    if os.path.exists(folder_path):
        for file_name in os.listdir(folder_path):
            if file_name.endswith('.ckpt') or file_name.endswith('.meta'):
                os.remove(os.path.join(folder_path, file_name))


def find_newest_ckpt_file(folder_path):
    ckpt_files = map(lambda f: os.path.join(folder_path, f),
                     filter(lambda f: f.endswith('.ckpt'),
                            os.listdir(folder_path)))
    return max(ckpt_files, key=os.path.getctime)


def train_model(net, dataset, ckpt_path):
    optimizer = nn.Momentum(net.trainable_params(), learning_rate=0.1, momentum=0.9)
    loss_fn = nn.MSELoss(reduction='mean')
    ckpt_config = CheckpointConfig(keep_checkpoint_max=1)
    ckpt_callback = ModelCheckpoint(prefix='parallel', directory=ckpt_path,
                                    config=ckpt_config)
    loss_monitor = LossMonitor(per_print_times=1)
    clean_all_ckpt_files(ckpt_path)
    model = Model(network=net, loss_fn=loss_fn, optimizer=optimizer)
    model.train(epoch=2, train_dataset=dataset, dataset_sink_mode=False, callbacks=[loss_monitor ,ckpt_callback])
    return find_newest_ckpt_file(ckpt_path)


def test_parallel_mp_compare_context_autoparallel():
    rank_id = int(os.environ.get('RANK_ID', -1))
    init(backend_name='hccl')

    # set_parallel_context    
    ms.set_seed(1)
    context.reset_auto_parallel_context()
    context.set_context(mode=context.GRAPH_MODE, device_target='Ascend', save_graphs = True, save_graphs_path = "context_ir")
    context.set_auto_parallel_context(parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)
    context_net = ParallelNetwork()
    context_dataset = FakeData(size=32, batch_size=8, image_size=(4, 4), num_classes=10, fakedata_mode=FakeDataInitMode.UniqueInit)
    context_ckpt_path = 'context_ckpt/context_rank_{}_ckpt'.format(rank_id)
    context_ckpt_file = train_model(context_net, context_dataset, context_ckpt_path)

    # AutoParallel(net)
    ms.set_seed(1)
    context.reset_auto_parallel_context()
    context.set_context(mode=context.GRAPH_MODE, device_target='Ascend', save_graphs = True, save_graphs_path = "parallel_ir")
    net = ParallelNetwork()
    parallel_net = AutoParallel(net)
    parallel_dataset = FakeData(size=32, batch_size=8, image_size=(4, 4), num_classes=10, fakedata_mode=FakeDataInitMode.UniqueInit)
    parallel_net.parallel_mode = ParallelMode.SEMI_AUTO_PARALLEL
    parallel_ckpt_path = 'parallel_ckpt/parallel_rank_{}_ckpt'.format(rank_id)
    parallel_ckpt_file = train_model(parallel_net, parallel_dataset, parallel_ckpt_path)






