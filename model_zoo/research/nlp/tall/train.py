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
get word2vec embeddings by running trian.py.
python train.py --device_target=[DEVICE_TARGET]
"""

import argparse
import ast
import os
import pickle
import time

import mindspore.nn as nn
from mindspore import context
from mindspore.common import set_seed
import mindspore.dataset as ds

from mindspore.nn import WithLossCell, TrainOneStepCell

from mindspore.train.model import Model
from mindspore.train.serialization import load_param_into_net, load_checkpoint, save_checkpoint
from mindspore.communication.management import init
from mindspore.context import ParallelMode

from src.config import CONFIG
from src.dataset import TrainDataset
from src.utils import *
from src.ctrl import CTRL, CTRL_Loss

def get_args():
    parser = argparse.ArgumentParser(description='Train CTRL')
    parser.add_argument('--device_target', type=str, default='Ascend', choices=['Ascend', 'GPU'],
                        help='device target, support Ascend and GPU.')
    parser.add_argument('--device_id', type=int, default=0, help='device id of GPU or Ascend.')
    parser.add_argument('--run_distribute', type=ast.literal_eval, default=False, help='run distribute.')
    parser.add_argument('--train_data_dir', type=str, default=None, help='the directory of train data.')
    parser.add_argument('--check_point_dir', type=str, default=None, help='the directory of train check_point.')

    args = parser.parse_args()
    return args

args = get_args()
cfg = CONFIG(data_dir=args.train_data_dir,
             log_dir=args.check_point_dir)
set_seed(cfg.seed)

if __name__ == '__main__':
    print("Set Context...")
    rank_size = int(os.getenv('RANK_SIZE')) if args.run_distribute else 1
    rank_id = int(os.getenv('RANK_ID')) if args.run_distribute else 0
    context.set_context(mode=cfg.mode, device_target=args.device_target,
                        device_id=args.device_id, save_graphs=False)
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
                               cfg.visual_dim, cfg.sentence_embed_dim, cfg.IoU, cfg.nIoU,
                               cfg.context_num, cfg.context_size)
    dataset = ds.GeneratorDataset(dataset, ["vis_sent", "offset"], shuffle=False,
                                  num_shards=rank_size, shard_id=rank_id)
    dataset = dataset.shuffle(buffer_size=cfg.buffer_size)
    dataset = dataset.batch(batch_size=cfg.batch_size)
    print('Done.')

    print("Get Model...")
    net = CTRL(cfg.visual_dim, cfg.sentence_embed_dim, cfg.semantic_dim, cfg.middle_layer_dim)
    loss = CTRL_Loss(cfg.lambda_reg)
    net_opt = nn.Adam(net.trainable_params(), learning_rate=cfg.lr, weight_decay=cfg.weight_decay)
    # net_opt = nn.Momentum(self.net.trainable_params(), cfg.vs_lr, cfg.momentum)
    model = Model(net, loss, net_opt, metrics=None)
    print('Done.')

    print("Train Model...")
    loss_meter = AverageMeter('loss')
    net = WithLossCell(net, loss)
    net = TrainOneStepCell(net, net_opt)
    net.set_train()
    for epoch in range(cfg.max_epoch):
        for inputs in dataset:
            output = net(*inputs)
            loss_meter.update(output.asnumpy())
            print(f"epoch:{epoch + 1}/{cfg.max_epoch}, {loss_meter}")
        if (epoch + 1) % 2 == 0:
            save_checkpoint(net, f"{cfg.log_dir}/epoch:{epoch + 1}_{loss_meter}.ckpt")
        loss_meter.reset()
    print('Done.')

    print("Save CTRL Model...")
    save_checkpoint(net, f"{cfg.log_dir}/lastest.ckpt")  # save word2vec embedding
    print('Done.')

    print("End.")
