# Copyright 2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# less required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

import os
import argparse
import logging
import ast

import mindspore
import mindspore.nn as nn
from mindspore import Model, context
from mindspore.communication.management import init, get_group_size, get_rank
from mindspore.train.callback import CheckpointConfig, ModelCheckpoint
from mindspore.context import ParallelMode
from mindspore.train.serialization import load_checkpoint, load_param_into_net
from mindspore.train.callback import TimeMonitor, LossMonitor

from src.unet import UNet
from src.data_loader import create_dataset
from src.loss import CrossEntropyWithLogits
from src.utils import StepLossTimeMonitor
from src.config import cfg_unet_ascend, cfg_unet_gpu


mindspore.set_seed(1)

def train_net(device_target,
              data_dir,
              cross_valid_ind=1,
              epochs=400,
              batch_size=16,
              lr=0.0001,
              run_distribute=False,
              cfg=None):

    args.ckpt_save_dir = cfg['save_checkpoint_path']
    args.rank = cfg['rank']

    if run_distribute:
        init()
        group_size = get_group_size()
        parallel_mode = ParallelMode.DATA_PARALLEL
        context.set_auto_parallel_context(parallel_mode=parallel_mode,
                                          device_num=group_size,
                                          gradients_mean=False)
        args.rank = get_rank() 
    
    args.rank_save_ckpt_flag = 0
    if cfg['is_save_on_master']:
        if args.rank == 0:
            args.rank_save_ckpt_flag = 1
    else:
        args.rank_save_ckpt_flag = 1
        
    net = UNet(n_channels=cfg['num_channels'], n_classes=cfg['num_classes'])
    if cfg['resume']:
        param_dict = load_checkpoint(cfg['resume_ckpt'])
        load_param_into_net(net, param_dict)

    criterion = CrossEntropyWithLogits()
    repeat_num = epochs
    if device_target == "GPU":
        repeat_num = 1
    train_dataset, _ = create_dataset(data_dir, repeat_num, batch_size, True, cross_valid_ind, run_distribute)
    train_data_size = train_dataset.get_dataset_size()
    print("dataset length is:", train_data_size)

    optimizer = nn.Adam(params=net.trainable_params(), learning_rate=lr, weight_decay=cfg['weight_decay'],
                        loss_scale=cfg['loss_scale'])

    loss_scale_manager = mindspore.train.loss_scale_manager.FixedLossScaleManager(cfg['FixedLossScaleManager'], False)

    model = Model(net, loss_fn=criterion, loss_scale_manager=loss_scale_manager, optimizer=optimizer, amp_level="O3")
    callbacks = []
    if args.rank_save_ckpt_flag:
        args.ckpt_save_dir =  args.ckpt_save_dir + "ckpt_" + str(args.rank) + "/"  
        save_ck_steps = train_data_size if device_target == "Ascend" else train_data_size * 400
        ckpt_config = CheckpointConfig(save_checkpoint_steps=save_ck_steps,
                                       keep_checkpoint_max=cfg['keep_checkpoint_max'])
        ckpoint_cb = ModelCheckpoint(prefix='ckpt_unet_medical_adam',
                                     directory=args.ckpt_save_dir,
                                     config=ckpt_config)   
        callbacks.append(ckpoint_cb) 
    print("============== Starting Training ==============")
    if device_target == "Ascend":
        callbacks.append(StepLossTimeMonitor(batch_size=batch_size))
        model.train(1, train_dataset, callbacks=callbacks, dataset_sink_mode=False)
    elif device_target == "GPU":
        callbacks.append(TimeMonitor(data_size=train_data_size))
        callbacks.append(LossMonitor())
        model.train(epochs, train_dataset, callbacks=callbacks, dataset_sink_mode=True)
    else:
        print("Not supported device")
    print("============== End Training ==============")




def get_args():
    parser = argparse.ArgumentParser(description='Train the UNet on images and target masks',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--device_target', type=str, default="Ascend", choices=['Ascend', 'GPU'],
                         help='device where the code will be implemented (default: Ascend)')
    parser.add_argument('-d', '--data_url', dest='data_url', type=str, default='data/',
                        help='data directory')
    parser.add_argument('-t', '--run_distribute', type=ast.literal_eval,
                        default=False, help='Run distribute, default: false.')

    return parser.parse_args()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    args = get_args()
    print("Training setting:", args)
    context.set_context(mode=context.GRAPH_MODE, device_target=args.device_target, save_graphs=False)
    if args.device_target == "Ascend":
        device_id = int(os.getenv('DEVICE_ID'))
        context.set_context(device_id=device_id)
    cfg_unet = cfg_unet_ascend if args.device_target == 'Ascend' else cfg_unet_gpu
    epoch_size = cfg_unet['epochs'] if not args.run_distribute else cfg_unet['distribute_epochs']
    batch_size = cfg_unet['batchsize'] if not args.run_distribute else cfg_unet['distribute_batchsize']
    train_net(device_target=args.device_target,
              data_dir=args.data_url,
              cross_valid_ind=cfg_unet['cross_valid_ind'],
              epochs=epoch_size,
              batch_size=batch_size,
              lr=cfg_unet['lr'],
              run_distribute=args.run_distribute,
              cfg=cfg_unet)
