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
from train_dataset import create_dataset
from config import config
from mindspore import context
from mindspore import Tensor
from model.model import resnet50, NetWithLossClass, TrainStepWrap, TestStepWrap
from mindspore.parallel._auto_parallel_context import auto_parallel_context
from mindspore.nn.optim.momentum import Momentum
from mindspore.nn.dynamic_lr import piecewise_constant_lr, warmup_lr
from mindspore.nn.optim.sgd import SGD
from mindspore.nn.loss import SoftmaxCrossEntropyWithLogits

from mindspore.train.model import Model, ParallelMode
from mindspore.train.serialization import load_param_into_net
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor
from mindspore.train.loss_scale_manager import FixedLossScaleManager
import mindspore.dataset.engine as de
from mindspore.communication.management import init
from mindspore.nn.metrics import Accuracy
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
    net = resnet50(class_num=config.class_num, is_train=True)
    loss_net = NetWithLossClass(net)

    if args_opt.do_train:
        dataset = create_dataset("/home/dingfeifei/datasets/faces_webface_112x112_raw_image", p=16, k=8, repeat_num=epoch_size)
        step_size = dataset.get_dataset_size()
        lr_1 = warmup_lr(0.01, 661*20, 661, 20)
        lr_2 = piecewise_constant_lr([40*661, 80*661, 100*661], [0.01, 0.001, 0.0001])
        lr = lr_1+lr_2
    
        train_net = TrainStepWrap(loss_net, lr, config.momentum)
        test_net = TestStepWrap(net)
        
        f = open("checkpoints/pretrained_resnet50.pkl", "rb")
        param_dict = pickle.load(f)
        load_param_into_net(net=train_net, parameter_dict=param_dict)
        
        model = Model(train_net, eval_network=test_net, metrics={"Accuracy": Accuracy()})

       # time_cb = TimeMonitor(data_size=step_size)
        loss_cb = LossMonitor()
        #cb = [time_cb, loss_cb]
        cb = [loss_cb]
        config_ck = CheckpointConfig(save_checkpoint_steps=config.save_checkpoint_steps,
                                    keep_checkpoint_max=config.keep_checkpoint_max)
        ckpt_cb = ModelCheckpoint(prefix="resnet", directory='/home/dingfeifei/code/ms/checkpoints/', config=config_ck)
        cb += [ckpt_cb]
        model.train(epoch_size, dataset, callbacks=cb, dataset_sink_mode=True)
