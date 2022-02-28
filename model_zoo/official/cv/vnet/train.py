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
"""vnet train."""

import shutil
import os
import argparse

import mindspore.nn as nn
from mindspore import Model
from mindspore import context, Tensor
from mindspore import dtype as mstype
from mindspore.train.model import ParallelMode
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor
from mindspore.common import set_seed
from mindspore.train.loss_scale_manager import FixedLossScaleManager
from mindspore.communication.management import init, get_rank, get_group_size

from src.config import vnet_cfg as cfg
from src.dataset import create_dataset
from src.vnet import VNet
from src.utils import datestr, dynamic_lr

parser = argparse.ArgumentParser(description='Vnet train running')
parser.add_argument('--device_target', type=str, default="Ascend", choices=['Ascend', 'GPU', 'CPU'],
                    help='device where the code will be implemented (default: Ascend)')
parser.add_argument('--run_distribute', type=int, default=0, help='0 -- run standalone, 1 -- run distribute')
parser.add_argument("--device_id", type=int, default=0, help="Device id, default is 0.")
parser.add_argument("--device_num", type=int, default=1, help="Use device nums, default is 1.")


def main():
    """Main entrance for training"""
    args = parser.parse_args()
    results_dir = './{}/vnet.{}.{}'.format(cfg.dirResult, cfg.task, datestr())

    if args.run_distribute:
        device_num = int(os.getenv('DEVICE_NUM'))
        context.set_context(mode=context.GRAPH_MODE, enable_auto_mixed_precision=True,
                            device_target=args.device_target, device_id=device_id)
        init()
        context.reset_auto_parallel_context()
        context.set_auto_parallel_context(device_num=device_num,
                                          parallel_mode=ParallelMode.DATA_PARALLEL,
                                          gradients_mean=True)
    else:
        context.set_context(mode=context.GRAPH_MODE, enable_auto_mixed_precision=True,
                            device_target=args.device_target, device_id=args.device_id)

    ckpt_dir = results_dir + '/ckpt'
    if os.path.exists(ckpt_dir):
        shutil.rmtree(ckpt_dir)
    os.makedirs(ckpt_dir, exist_ok=True)

    if args.run_distribute:
        ds_train = create_dataset(mode='Train',
                                  parameters=cfg,
                                  batch_size=cfg.batch_size,
                                  num_of_workers=8,
                                  num_of_epoch=1,
                                  is_distributed=True,
                                  rank=get_rank(),
                                  group_size=get_group_size(),
                                  seed=0)
    else:
        ds_train = create_dataset(mode='Train',
                                  parameters=cfg,
                                  batch_size=cfg.batch_size,
                                  num_of_workers=8,
                                  num_of_epoch=1)

    network = VNet()
    network.set_train()
    net_loss = nn.DiceLoss()
    lr = Tensor(dynamic_lr(cfg, ds_train.get_dataset_size()), mstype.float32)
    net_opt = nn.Adam(network.trainable_params(), lr)
    scale_manager = FixedLossScaleManager(256, drop_overflow_update=False)
    model = Model(network, net_loss, net_opt, loss_scale_manager=scale_manager)
    if not cfg.dirTestImage:
        time_cb = TimeMonitor(data_size=ds_train.get_dataset_size())
        config_ck = CheckpointConfig(keep_checkpoint_max=10, saved_network=network)
        ckpoint_cb = ModelCheckpoint(prefix="checkpoint_vnet", directory=ckpt_dir, config=config_ck)
        print("============== Starting Training fold {} ==============".format(str(cfg.fold)))
        model.train(cfg.epochs, ds_train, callbacks=[time_cb, ckpoint_cb, LossMonitor()])


if __name__ == '__main__':
    set_seed(1)
    main()
