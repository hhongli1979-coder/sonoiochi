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
"""
######################## train VNet example ########################
train VNet and get network model files :
python train.py
"""

import os
import shutil
import glob
import argparse
from src.config import vnet_cfg as cfg
from src.dataset import create_dataset
from src.vnet import *
from src.utils import *
import mindspore.nn as nn
from mindspore import context, Tensor
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor
from mindspore import Model
from mindspore.nn.metrics import Accuracy
from mindspore.common import set_seed


parser = argparse.ArgumentParser(description='MindSpore VNet Example')
parser.add_argument('--device_target', type=str, default="Ascend", choices=['Ascend', 'GPU', 'CPU'],
                    help='device where the code will be implemented (default: Ascend)')
parser.add_argument('--dev_id', type=int, default=6, help='choose device id')
args = parser.parse_args()
set_seed(1)

def main():
    """Main entrance for training"""
    results_dir = './{}/vnet.{}.{}'.format(cfg.dirResult, cfg.task, datestr())
    args = parser.parse_args()
    context.set_context(mode=context.PYNATIVE_MODE, enable_auto_mixed_precision=True,
                        device_target=args.device_target, device_id=args.dev_id)

    ckpt_dir = results_dir + '/fold_' + str(cfg.fold) + '/ckpt'
    script_dir = results_dir + '/fold_' + str(cfg.fold) 
    if os.path.exists(ckpt_dir):
        shutil.rmtree(ckpt_dir)
    os.makedirs(ckpt_dir, exist_ok=True)
    create_exp_dir(script_dir, scripts_to_save=glob.glob('*.py'))

    ds_train = create_dataset(mode='Train', parameters=cfg, batch_size=cfg.batch_size, num_of_workers=8, num_of_epoch=1)

    network = VNet()
    net_loss = nn.DiceLoss()
    lr = get_lr(cfg.lr, 0.001, 0.1, 100, cfg.epochs, ds_train.get_dataset_size(),'cosine')
    # lr = get_lr(cfg.lr, 0.001, 0.1, 100, cfg.epochs, ds_train.get_dataset_size(),'cosine') 0.71
    lr = Tensor(lr)
    # net_opt = nn.Adam(network.trainable_params(), cfg.lr)
    # net_opt = nn.SGD(network.trainable_params(), lr)
    net_opt = nn.Momentum(network.trainable_params(), lr, momentum=0.9)
    model = Model(network, net_loss, net_opt, amp_level="O3")

    if not cfg.dirTestImage:

        time_cb = TimeMonitor(data_size=ds_train.get_dataset_size())
        config_ck = CheckpointConfig(keep_checkpoint_max=10, saved_network=network)
        ckpoint_cb = ModelCheckpoint(prefix="checkpoint_vnet", directory=ckpt_dir, config=config_ck)

        print("============== Starting Training fold {} ==============".format(str(cfg.fold)))
        model.train(cfg.epochs, ds_train, callbacks=[time_cb, ckpoint_cb, LossMonitor()])
        
    

if __name__ == '__main__':
    main()