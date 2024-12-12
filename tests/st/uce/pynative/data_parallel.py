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
import time
import numpy as np
import mindspore as ms
import mindspore.dataset as ds
from mindspore import nn, train, ops, Parameter, Tensor
from mindspore.train import Model
from mindspore.common.initializer import Normal
from mindspore.ops import operations as P
from mindspore.communication import init, get_rank, get_group_size
from mindspore.train import LossMonitor
from mindspore.train import ModelCheckpoint

ms.set_context(max_device_memory="2GB")
# ms.set_context(mode=ms.GRAPH_MODE, jit_level='O0')
exec_mode = ms.PYNATIVE_MODE if os.environ.get('EXEC_MODE', 'GRAPH') == 'PYNATIVE' else ms.GRAPH_MODE
print(f'@@@@@@@@@@@@ exec_mode = {exec_mode}')
ms.set_context(mode=exec_mode, jit_level='O0')
# ms.set_context(pynative_synchronize=True)
ms.set_context(save_graphs=True, save_graphs_path='ms_graphs')
ms.set_auto_parallel_context(parallel_mode=ms.ParallelMode.DATA_PARALLEL, gradients_mean=True)
init()
ms.set_seed(1)
np.random.seed(1)

class IdentityFaultNet(nn.Cell):
    def __init__(self, fault_step):
        super(IdentityFaultNet, self).__init__()
        self.fault_step = fault_step
        self.quant = ops.auto_generate.DynamicQuantExt()
        self.step_cnt = Parameter(Tensor([0], ms.int32), name="step_cnt", requires_grad=False)
        self.xq_out = Tensor(np.ones([1, 5], dtype=np.float16))
        self.smooth_scales = Tensor([os.getpid(), 0, 1, 0, 0], ms.int32)
        self.smooth_scales_param = Parameter(Tensor(np.ones([1, 5], dtype=np.float16)), name="quant_out", requires_grad=False)

    def construct(self, x):
        if self.step_cnt == self.fault_step:
            self.step_cnt += 1
            u = ops.Depend()(self.smooth_scales, self.step_cnt)
            v = self.quant(self.xq_out, u)
            w = ops.Depend()(1, v)
            self.smooth_scales_param = ops.add(self.xq_out, w)
        else:
            self.step_cnt += 1
        return x

class IdentityNet(nn.Cell):
    def __init__(self, fault_step):
        super(IdentityNet, self).__init__()

    def construct(self, x):
        return x

fault_net_count = 0
def CreateFaultNet(fault_step, fault_rank):
    global fault_net_count
    net = IdentityFaultNet(fault_step)  if fault_net_count == 0 and get_rank() == fault_rank else IdentityNet(fault_step)
    fault_net_count += 1
    return net



class LeNet5(nn.Cell):
    """
    Lenet network

    Args:
        num_class (int): Number of classes. Default: 10.
        num_channel (int): Number of channels. Default: 1.

    Returns:
        Tensor, output tensor.

    Examples:
        >>> LeNet5(num_class=10)

    """
    def __init__(self, num_class=10, num_channel=1):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(num_channel, 6, 5, pad_mode='valid')
        self.conv2 = nn.Conv2d(6, 16, 5, pad_mode='valid')
        self.relu = nn.ReLU()
        self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Dense(16 * 5 * 5, 120, weight_init=Normal(0.02))
        self.fc2 = nn.Dense(120, 84, weight_init=Normal(0.02))
        self.fc3 = nn.Dense(84, num_class, weight_init=Normal(0.02))
        self.fault_net = CreateFaultNet(fault_step=3, fault_rank=0)

    def construct(self, x):
        '''
        Forward network.
        '''
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        x = self.fault_net(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def create_dataset(batch_size):
    # """create dataset"""
    # Random-accessible object as input source
    class RandomAccessDataset:
        def __init__(self):
            self.dataset_size = 20

        def __getitem__(self, index):
            image_np = np.random.randn(batch_size, 1, 32, 32).astype(np.float32)
            label_np = np.random.randint(low=0, high=10, size=batch_size, dtype=np.int32)
            return ms.Tensor(image_np), ms.Tensor(label_np)

        def __len__(self):
            return self.dataset_size

    loader = RandomAccessDataset()
    rank_id = get_rank()
    rank_size = get_group_size()
    return ds.GeneratorDataset(source=loader, column_names=["image", "label"], num_shards=rank_size, shard_id=rank_id)


class Print_info(train.Callback):
    def step_end(self, run_context):
        cb_params = run_context.original_args()
        print("@@@@@@@@@@@@ step_num:", cb_params.cur_step_num, flush=True)
        time.sleep(1)


def model_train(data_set, net):
    loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True)
    loss_scale_manager = ms.FixedLossScaleManager(1024., False)
    optim = nn.Momentum(params=net.trainable_params(), learning_rate=0.1, momentum=0.9)
    optim_wrapper = nn.OptTFTWrapper(optim)
    model = Model(net, loss_fn=loss, optimizer=optim_wrapper, metrics=None, loss_scale_manager=loss_scale_manager)
    tft_cb = train.TFTRegister(0, "127.0.0.1", 30051, "./ttp_checkpoints/")
    rank_id = get_rank()
    model.train(12, data_set, dataset_sink_mode=True, sink_size=1, callbacks=[tft_cb, Print_info(), LossMonitor(), ModelCheckpoint(directory="{}".format(rank_id))])


if __name__ == '__main__':
    dataset = create_dataset(batch_size=32)
    network = LeNet5()
    model_train(dataset, network)
