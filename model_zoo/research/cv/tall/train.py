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
"""
python train.py --device_target=[DEVICE_TARGET] --train_data_dir=[TRAIN_DATA_DIR]
"""

import argparse
import ast
import os

import mindspore.nn as nn
from mindspore import context
from mindspore.common import set_seed
import mindspore.dataset as ds

from mindspore.nn import WithLossCell, TrainOneStepCell

from mindspore.train.model import Model
from mindspore.train.serialization import save_checkpoint
from mindspore.communication.management import init
from mindspore.context import ParallelMode
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor

from src.config import CONFIG
from src.dataset import TrainDataset
from src.utils import AverageMeter
from src.ctrl import CTRL, CTRL_Loss

def get_args():
    parser = argparse.ArgumentParser(description='Train CTRL')
    parser.add_argument('--device_target', type=str, default='Ascend', choices=['Ascend'],
                        help='device target, only support Ascend.')
    parser.add_argument('--device_id', type=int, default=0, help='device id of GPU or Ascend.')
    parser.add_argument('--run_distribute', type=ast.literal_eval, default=False, help='run distribute.')
    parser.add_argument('--train_data_dir', type=str, default=None, help='the directory of train data.')
    parser.add_argument('--check_point_dir', type=str, default=None, help='the directory of train check_point.')
    return parser.parse_args()

args = get_args()
cfg = CONFIG(data_dir=args.train_data_dir,
             log_dir=args.check_point_dir)
set_seed(cfg.seed)

if __name__ == '__main__':
    print("Set Context...")
    rank_size = int(os.getenv('RANK_SIZE')) if args.run_distribute else 1
    rank_id = int(os.getenv('RANK_ID')) if args.run_distribute else 0
    context.set_context(mode=cfg.mode, device_target=args.device_target,
                        device_id=cfg.device_id, save_graphs=False)
    if args.run_distribute:
        print("Init distribute train...")
        init()
        context.reset_auto_parallel_context()
        context.set_auto_parallel_context(device_num=rank_size,
                                          parallel_mode=ParallelMode.DATA_PARALLEL,
                                          gradients_mean=True)
    print('Done.')

    print("Get Dataset...")
    dataset = TrainDataset(cfg.train_feature_dir, cfg.train_csv_path, cfg.valid_csv_path,
                           cfg.visual_dim, cfg.sentence_embed_dim, cfg.IoU, cfg.nIoL,
                           cfg.context_num, cfg.context_size)
    dataset = ds.GeneratorDataset(dataset, ["vis_sent", "offset"], shuffle=False,
                                  num_shards=rank_size, shard_id=rank_id)
    dataset = dataset.shuffle(buffer_size=cfg.buffer_size)
    dataset = dataset.batch(batch_size=cfg.batch_size)
    print('Done.')

    print("Get Model...")
    net = CTRL(cfg.visual_dim, cfg.sentence_embed_dim, cfg.semantic_dim, cfg.middle_layer_dim)
    loss = CTRL_Loss(cfg.lambda_reg)
    if cfg.optimizer == 'Adam':
        net_opt = nn.Adam(net.trainable_params(), learning_rate=cfg.lr, weight_decay=cfg.weight_decay)
    elif cfg.optimizer == 'Momentum':
        net_opt = nn.Momentum(net.trainable_params(), cfg.lr, cfg.momentum)
    elif cfg.optimizer == 'SGD':
        net_opt = nn.SGD(net.trainable_params(), learning_rate=cfg.lr)
    else:
        raise ValueError("cfg.optimizer is null")
    model = Model(net, loss, net_opt, metrics=None)
    print('Done.')

    print("Train Model...")
    loss_meter = AverageMeter('loss')
    config_ck = CheckpointConfig(save_checkpoint_steps=cfg.save_checkpoint_steps,
                                 keep_checkpoint_max=cfg.keep_checkpoint_max)
    ckpoint = ModelCheckpoint(prefix="checkpoint_CTRL", directory=cfg.log_dir, config=config_ck)
    model.train(cfg.max_epoch, dataset, callbacks=[ckpoint, LossMonitor(), TimeMonitor()], dataset_sink_mode=False)
    print('Done.')

    print("Save CTRL Model...")
    save_checkpoint(net, f"{cfg.log_dir}/latest.ckpt")
    print('Done.')

    print("End.")
