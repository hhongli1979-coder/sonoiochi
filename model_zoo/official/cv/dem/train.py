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
######################## train DEM ########################
train DEM
python train.py --data_path = /YourDataPath \
                --dataset = AwA or CUB \
                --train_mode = att, word or fusion
"""
import time
import sys

import mindspore.nn as nn
from mindspore import context
from mindspore import save_checkpoint
from mindspore import dataset as ds
from mindspore import Model
from mindspore.train.callback import LossMonitor

from src.dataset import dataset_AwA, dataset_CUB, SingleDataIterable, DoubleDataIterable
from src.demnet import MyTrainOneStepCell, MyWithLossCell
from src.set_parser import set_parser
from src.utils import acc_cfg, backbone_cfg, ckpt_file_path_cfg, param_cfg, withlosscell_cfg, save_min_acc_cfg
#from src.accuracy import compute_accuracy_att, compute_accuracy_word, compute_accuracy_fusion

if __name__ == "__main__":
    # Set graph mode, device id
    args = set_parser()
    context.set_context(mode=context.GRAPH_MODE, \
                        device_target=args.device_target, \
                        device_id=args.device_id)
    # Initialize parameters
    pred_len = acc_cfg(args)
    lr, weight_decay, clip_param = param_cfg(args)
    batch_size = args.batch_size
    ckpt_path_root = args.ckpt_path_root
    ckpt_path_dataset, ckpt_path_mode = ckpt_file_path_cfg(args)

    # Loading datasets and iterators
    if args.dataset == 'AwA':
        train_x, train_att, train_word, \
        test_x, test_att, test_word, \
        test_label, test_id = dataset_AwA(args.data_path)
        if args.train_mode == 'att':
            custom_data = ds.GeneratorDataset(SingleDataIterable(train_att, train_x), ['label', 'data'], shuffle=True)
        elif args.train_mode == 'word':
            custom_data = ds.GeneratorDataset(SingleDataIterable(train_word, train_x), ['label', 'data'], shuffle=True)
        elif args.train_mode == 'fusion':
            custom_iter = DoubleDataIterable(train_att, train_word, train_x)
            custom_data = ds.GeneratorDataset(custom_iter, ['label1', 'label2', 'data'], shuffle=True)
    elif args.dataset == 'CUB':
        train_att, train_x, \
        test_x, test_att, \
        test_label, test_id = dataset_CUB(args.data_path)
        if args.train_mode == 'att':
            custom_data = ds.GeneratorDataset(SingleDataIterable(train_att, train_x), ['label', 'data'], shuffle=True)
        elif args.train_mode == 'word':
            print("Warning: Do not support wordvector mode training in CUB dataset.")
            print("Only attribute mode is supported in this dataset.")
            sys.exit(0)
        elif args.train_mode == 'fusion':
            print("Warning: Do not support wordvector mode training in CUB dataset.")
            print("Only attribute mode is supported in this dataset.")
            sys.exit(0)
    custom_data = custom_data.batch(batch_size)

    # Build network
    net = backbone_cfg(args)
    loss_fn = nn.MSELoss(reduction='mean')
    optim = nn.Adam(net.trainable_params(), lr, weight_decay)
    MyWithLossCell = withlosscell_cfg(args)
    loss_net = MyWithLossCell(net, loss_fn)
    train_net = MyTrainOneStepCell(loss_net, optim)
    model = Model(train_net)

    # Train
    start = time.time()
    acc_max = 0
    save_min_acc = save_min_acc_cfg(args)
    ckpt_file_name = ckpt_path_root + '/train_' \
                     + ckpt_path_dataset + '_' \
                     + ckpt_path_mode + '.ckpt'
    interval_step = args.interval_step
    epoch = args.epoch
    print("============== Starting Training ==============")
    model.train(epoch, train_dataset=custom_data, callbacks=LossMonitor(interval_step), dataset_sink_mode=False)
    save_checkpoint(net, ckpt_file_name)
    end = time.time()
    print("total time:", end - start)
    ##### Used to calculate real-time accuracy and update model
    # for i in range(epoch):
    #     model.train(1, train_dataset=custom_data, callbacks=LossMonitor(interval_step), dataset_sink_mode=False)
    #     if args.train_mode == 'att':
    #         acc = compute_accuracy_att(net, pred_len, test_att, test_x, test_id, test_label)
    #     elif args.train_mode == 'word':
    #         acc = compute_accuracy_word(net, pred_len, test_word, test_x, test_id, test_label)
    #     else:
    #         acc = compute_accuracy_fusion(net, pred_len, test_att, test_word, test_x, test_id, test_label)
    #     if acc > acc_max:
    #         acc_max = acc
    #         if acc_max > save_min_acc:
    #             save_checkpoint(net, ckpt_file_name)
    #     print('epoch:', i + 1, 'accuracy =', acc)
    # end = time.time()
    # print("total time:", end - start)
