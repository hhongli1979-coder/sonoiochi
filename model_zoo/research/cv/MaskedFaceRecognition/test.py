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
"""train_imagenet."""
import os
import sys
import argparse
import random
import numpy as np
from test_dataset import create_dataset
from config import config
from mindspore import context
from mindspore import Tensor
from model.model import resnet50, TrainStepWrap, NetWithLossClass
from mindspore.parallel._auto_parallel_context import auto_parallel_context
import mindspore.nn as nn
from mindspore.nn.optim.momentum import Momentum
from mindspore.nn.optim.sgd import SGD
from mindspore.nn.loss import SoftmaxCrossEntropyWithLogits
from mindspore.nn.dynamic_lr import piecewise_constant_lr, warmup_lr
from mindspore.train.model import Model, ParallelMode

from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor
from mindspore.train.loss_scale_manager import FixedLossScaleManager
import mindspore.dataset.engine as de
from mindspore.communication.management import init
from mindspore.nn.metrics import Accuracy
from mindspore.train.serialization import load_checkpoint, load_param_into_net
import mindspore.common.dtype as mstype
import numpy as np
from utils.distance import compute_dist, compute_score
import pickle

random.seed(1)
np.random.seed(1)
de.config.set_seed(1)

parser = argparse.ArgumentParser(description='Image classification')
parser.add_argument('--do_train', type=bool, default=True, help='Do train or not.')
parser.add_argument('--do_eval', type=bool, default=False, help='Do eval or not.')
parser.add_argument('--data_url', type=str, default=None, help='Dataset path')
parser.add_argument('--train_url', type=str, default=None, help='Train output path')
args_opt = parser.parse_args()


context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", save_graphs=False)

local_data_url = 'data'
local_train_url = 'ckpt'

class Logger(object):
    def __init__(self, logFile ="log_max.txt"):
        self.terminal = sys.stdout
        self.log = open(logFile,'a')

    def write(self,message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        pass

sys.stdout = Logger("log/log.txt")
        


if __name__ == '__main__':
    epoch_size = 120
    net = resnet50(class_num=config.class_num, is_train=False)
    loss_net = NetWithLossClass(net, is_train=False)
    
    lr_1 = warmup_lr(0.01, 661*20, 661, 20)
    lr_2 = piecewise_constant_lr([40*661, 80*661, 100*661], [0.01, 0.001, 0.0001])
    lr = lr_1 + lr_2
   
    train_net = TrainStepWrap(loss_net, lr, config.momentum, is_train=False)
    

    query_dataset = create_dataset(data_dir=os.path.join('/home/dingfeifei/datasets','test/query'), p=16, k=8, repeat_num=epoch_size)
    gallery_dataset = create_dataset(data_dir=os.path.join('/home/dingfeifei/datasets','test/gallery'), p=16, k=8, repeat_num=epoch_size)

    load_checkpoint("/home/dingfeifei/code/ms/checkpoints/40.ckpt", net=train_net)

    q_feats, q_labels, g_feats, g_labels = [], [], [], []
    for data, gt_classes, theta in query_dataset:
        output = train_net(data, gt_classes, theta)
        output = output.asnumpy()
        label = gt_classes.asnumpy()
        q_feats.append(output)
        q_labels.append(label)
    q_feats = np.vstack(q_feats)
    q_labels = np.hstack(q_labels)
    
    for data, gt_classes, theta in gallery_dataset:
        output = train_net(data, gt_classes, theta)
        output = output.asnumpy()
        label = gt_classes.asnumpy()
        g_feats.append(output)
        g_labels.append(label)
    g_feats = np.vstack(g_feats)
    g_labels = np.hstack(g_labels)
    
    q_g_dist = compute_dist(q_feats, g_feats, type='cosine')
    mAP, cmc_scores = compute_score(q_g_dist, q_labels, g_labels)
    print(mAP, cmc_scores)

