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
    print("debug")
    print(data_expected)
    print(data_me)
    if np.any(np.isnan(data_expected)):
        assert np.allclose(data_expected, data_me, rtol, atol, equal_nan=equal_nan)
    elif not np.allclose(data_expected, data_me, rtol, atol, equal_nan=equal_nan):
        _count_unequal_element(data_expected, data_me, rtol, atol)
    else:
        assert True


def create_dataset(batch_size):
    """create dataset"""
    dataset_path = "/mnt/nvme_1_3_4/h00842275/project/MNIST_Data/train"
    dataset = ds.MnistDataset(dataset_path)
    # print("debug dataset")
    # print("debug context dataset:")
    # context_iterator = dataset.create_dict_iterator()
    # n = 1
    # for data in context_iterator:
    #     if n > 5:
    #         break
    #     n += 1
    #     print(data["image"], data["label"])
        
    image_transforms = [
        ds.vision.Rescale(1.0 / 255.0, 0),
        ds.vision.Normalize(mean=(0.1307,), std=(0.3081,)),
        ds.vision.HWC2CHW()
    ]
    label_transform = ds.transforms.TypeCast(ms.int32)
    dataset = dataset.map(image_transforms, 'image')
    dataset = dataset.map(label_transform, 'label')
    dataset = dataset.batch(batch_size)

    n = 320  
    cropped_mnist_ds = dataset.take(n)
    return cropped_mnist_ds

# def create_dataset(seed):
#     # 先准备足够的数据量
#     num_batches = 3200 // 32
#     all_input_data = []
#     all_label_data = []
#     for _ in range(num_batches):
#         np.random.seed(_)
#         input_data = ms.Tensor(np.random.randn(32, 1, 28, 28), ms.float32)
#         label_data = ms.Tensor(np.random.randint(0, 10, size=32), ms.int32)
#         all_input_data.append(input_data)
#         all_label_data.append(label_data)

#     input_data_concat = ms.Tensor(np.concatenate([data.asnumpy() for data in all_input_data]), ms.float32)
#     label_data_concat = ms.Tensor(np.concatenate([data.asnumpy() for data in all_label_data]), ms.int32)

#     def generator_func():
#         for i in range(input_data_concat.shape[0]):
#             yield (input_data_concat[i], label_data_concat[i])

#     dataset = GeneratorDataset(generator_func, ["image", "label"])
#     dataset = dataset.batch(32)
#     return dataset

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
            img = np.reshape(np.arange(total_size) * 0.0001, self.total_batch_data_size)
        else:
            img = np.random.randn(*self.total_batch_data_size)
        target = np.random.randint(0, self.num_classes, size=(self.rank_size, self.rank_batch_size))
        np.random.set_state(rng_state)
        img = img[self.rank_id]
        target = target[self.rank_id]
        img_ret = img.astype(self.image_data_type)
        target_ret = target.astype(self.label_data_type)
        if self.is_onehot:
            target_onehot = np.zeros(shape=(self.rank_batch_size, self.num_classes))
            target_onehot[np.arange(self.rank_batch_size), target] = 1
            target_ret = target_onehot.astype(self.label_data_type)
        return Tensor(img_ret), Tensor(target_ret)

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

class Network(nn.Cell):
    """Network"""
    def __init__(self):
        super().__init__()
        self.flatten = ops.Flatten()
        #self.fc1_weight = ms.Parameter(initializer("zeros", [28*28, 512], ms.float32))
        #self.fc2_weight = ms.Parameter(initializer("zeros", [512, 512], ms.float32))
        #self.fc3_weight = ms.Parameter(initializer("zeros", [512, 10], ms.float32))

        self.fc1_weight = ms.Parameter(Tensor(np.full([28*28, 512], 0.01, np.float32)), name = "fc1")
        # self.fc2_weight = ms.Parameter(Tensor(np.full([512, 512], 0.01, np.float32)), name = "fc2")
        # self.fc3_weight = ms.Parameter(Tensor(np.full([512, 10], 0.01, np.float32)), name = "fc3")

        self.matmul1 = ops.MatMul()
        self.relu1 = ops.ReLU()
        self.matmul2 = ops.MatMul()
        self.relu2 = ops.ReLU()
        self.matmul3 = ops.MatMul()

    def construct(self, x):
        x = self.flatten(x)
        x = self.matmul1(x, self.fc1_weight)
        x = self.relu1(x)
        return x
        # x = self.matmul2(x, self.fc2_weight)
        # x = self.relu2(x)
        # logits = self.matmul3(x, self.fc3_weight)
        # return logits


class ParallelNetwork(nn.Cell):
    """Network"""
    def __init__(self):
        super().__init__()
        self.flatten = ops.Flatten()
        # self.fc1_weight = ms.Parameter(initializer("zeros", [28*28, 512], ms.float32))
        # self.fc2_weight = ms.Parameter(initializer("zeros", [512, 512], ms.float32))
        # self.fc3_weight = ms.Parameter(initializer("zeros", [512, 10], ms.float32))

        self.fc1_weight = ms.Parameter(Tensor(np.full([28*28, 512], 0.01, np.float32)), name = "fc1")
        # self.fc2_weight = ms.Parameter(Tensor(np.full([512, 512], 0.01, np.float32)), name = "fc2")
        # self.fc3_weight = ms.Parameter(Tensor(np.full([512, 10], 0.01, np.float32)), name = "fc3")

        self.matmul1 = ops.MatMul().shard(((2, 1), (1, 2)))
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
    optimizer = nn.SGD(net.trainable_params(), 1e-2)
    loss_fn = nn.CrossEntropyLoss()
    ckpt_config = CheckpointConfig(keep_checkpoint_max=1)
    ckpt_callback = ModelCheckpoint(prefix='parallel', directory=ckpt_path,
                                    config=ckpt_config)
    loss_monitor = LossMonitor(per_print_times=5)
    clean_all_ckpt_files(ckpt_path)
    model = Model(network=net, loss_fn=loss_fn, optimizer=optimizer)
    model.train(epoch=2, train_dataset=dataset, dataset_sink_mode=False, callbacks=[loss_monitor ,ckpt_callback])
    return find_newest_ckpt_file(ckpt_path)

import pandas as pd
def datasetToCsv(interator, path):
    data_list = []
    for data in interator:
        image = data["image"].asnumpy()
        label = data["label"].asnumpy()[0]
        temp_dict = {
            "image": image,
            "label": label
        }
        data_list.append(temp_dict)

    df = pd.DataFrame(data_list)
    df.to_csv(path)




def test_parallel_mp_compare_context_autoparallel():
    rank_id = int(os.environ.get('RANK_ID', -1))
    inputs = Tensor(np.random.randn(8, 28, 28).astype(np.float32))
    init(backend_name='hccl')

    # set_context    
    context.reset_auto_parallel_context()
    context.set_context(mode=context.GRAPH_MODE, device_target='Ascend', save_graphs = True)
    context.set_auto_parallel_context(parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL)
    ms.set_seed(123)
    context_net = ParallelNetwork()
    #context_dataset = create_dataset(32)
    context_dataset = FakeData(size=640, batch_size=8, image_size=(28, 28), num_classes=10, fakedata_mode=FakeDataInitMode.OnesInit)
    
    
    #print("debug context dataset:")
    #context_iterator = context_dataset.create_dict_iterator()
    #datasetToCsv(context_iterator, 'context.csv')
    
    # for data in context_iterator:
    #     print(data["image"], data["label"])
    #     print(data["image"].shape, data["label"].shape)

    context_ckpt_path = './context_rank_{}_ckpt'.format(rank_id)
    context_ckpt_file = train_model(context_net, context_dataset, context_ckpt_path)

    # AutoParallel(net)
    context.reset_auto_parallel_context()
    context.set_context(mode=context.GRAPH_MODE, device_target='Ascend', save_graphs = True)
    ms.set_seed(123)
    net = ParallelNetwork()
    parallel_net = AutoParallel(net)
    #parallel_dataset = create_dataset(32)
    parallel_dataset = FakeData(size=640, batch_size=8, image_size=(28, 28), num_classes=10, fakedata_mode=FakeDataInitMode.OnesInit)

    # print("debug parallel dataset:")
    # parallel_iterator = parallel_dataset.create_dict_iterator()
    # datasetToCsv(parallel_iterator, 'parallel.csv')
    
    # for data1, data2 in zip(context_iterator, parallel_iterator):
    #     if not np.array_equal(data1["image"].asnumpy(), data2["image"].asnumpy()) or data1["label"]!= data2["label"]:
    #         assert False
    
    # for data in parallel_iterator:
    #     print(data["image"], data["label"])
    parallel_net.parallel_mode = ParallelMode.SEMI_AUTO_PARALLEL
    parallel_ckpt_path = './parallel_rank_{}_ckpt'.format(rank_id)
    parallel_ckpt_file = train_model(parallel_net, parallel_dataset, parallel_ckpt_path)

    standalone_network = Network()
    standalone_network2 = copy.deepcopy(standalone_network)
    load_param_into_net(standalone_network, load_checkpoint(context_ckpt_file))
    context_output = standalone_network(inputs)
    load_param_into_net(standalone_network2, load_checkpoint(parallel_ckpt_file))
    parallel_out = standalone_network2(inputs)
    allclose_nparray(context_output.asnumpy(), parallel_out.asnumpy(), 0.001, 0.001)





