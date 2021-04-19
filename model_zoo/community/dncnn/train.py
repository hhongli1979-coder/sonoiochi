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
"""train dncnn"""
import os
import re
import glob
import argparse

import mindspore.dataset as ds
from mindspore import nn
from mindspore import context, Model
from mindspore.context import ParallelMode
from mindspore.communication.management import init, get_rank, get_group_size
from mindspore.train.serialization import load_param_into_net, load_checkpoint
from mindspore.train.callback import CheckpointConfig, ModelCheckpoint, LossMonitor, TimeMonitor

from src.networks import DnCNN
from src.loss import AVERAGELoss
from src.utils import get_param_groups, steps_lr
from src.dataset import DenoisingDataset
from src.config import config

os.environ['CUDA_VISIBLE_DEVICES'] = '3,4'

# Params
parser = argparse.ArgumentParser(description='Mindspore DnCNN')
parser.add_argument('--train_data', default='/storage/dncnn/data/Train400', type=str, help='path of train data')
parser.add_argument('--is_distributed', default=True, type=bool, help='distribute training')
args = parser.parse_args()

batch_size = config.batch_size
n_epoch = config.epoch
sigma = config.sigma

save_dir = os.path.join('models', config.model+'_' + 'sigma' + str(sigma))
if not os.path.exists('models'):
    os.mkdir('models')
if not os.path.exists(save_dir):
    os.mkdir(save_dir)


def findLastCheckpoint(save_dir_):
    """find last ckpt file"""
    file_list = glob.glob(os.path.join(save_dir_, 'dncnn_*.ckpt'))
    if file_list:
        epochs_exist = []
        for file_ in file_list:
            result = re.findall(".*model_(.*).pth.*", file_)
            epochs_exist.append(int(result[0]))
        initial_epoch_ = max(epochs_exist)
    else:
        initial_epoch_ = 0
    return initial_epoch_


if __name__ == '__main__':
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')  # GRAPH_MODE  PYNATIVE_MODE

    if args.is_distributed:
        init()
        args.rank = get_rank()
        args.group_size = get_group_size()
        device_num = args.group_size
        context.reset_auto_parallel_context()
        context.set_auto_parallel_context(device_num=device_num, parallel_mode=ParallelMode.DATA_PARALLEL,
                                          gradients_mean=True, all_reduce_fusion_config=[2, 18])

    print('============== Building model ==============')
    net = DnCNN()

    initial_epoch = findLastCheckpoint(save_dir)  # load the last model
    if initial_epoch > 0:
        print('resuming by loading epoch %03d' % initial_epoch)
        load_param_into_net(net, load_checkpoint(os.path.join(save_dir, 'model_%03d.pth' % initial_epoch)))

    # dataset
    DDataset = DenoisingDataset(args.train_data, sigma)
    train_dataset = ds.GeneratorDataset(DDataset, ["noised_img", "noise"], shuffle=True)
    train_dataset = train_dataset.batch(config.batch_size, drop_remainder=True)
    train_data_size = train_dataset.get_dataset_size()

    criterion = AVERAGELoss()
    # lr = CosineAnnealingLR(config.lr, n_epoch, train_data_size, n_epoch).get_lr()
    lr = steps_lr(config.lr, n_epoch*train_data_size, train_data_size)
    optimizer = nn.Adam(get_param_groups(net), learning_rate=lr)

    model = Model(net, loss_fn=criterion, optimizer=optimizer, amp_level="O3")

    ckpt_config = CheckpointConfig(save_checkpoint_steps=train_data_size,
                                   keep_checkpoint_max=20)
    save_ckpt_path = os.path.join(save_dir, 'ckpt_' + str(args.rank) + '/')
    ckpoint_cb = ModelCheckpoint(prefix='dncnn',
                                 directory=save_ckpt_path,
                                 config=ckpt_config)
    loss_cb = LossMonitor(per_print_times=train_data_size)  # per_print_times=train_data_size
    time_cb = TimeMonitor(data_size=train_data_size)  # data_size=train_data_size

    print("============== Starting Training ==============")
    model.train(n_epoch-initial_epoch, train_dataset, callbacks=[ckpoint_cb, loss_cb, time_cb],
                dataset_sink_mode=False)
    print("============== End Training ==============")
