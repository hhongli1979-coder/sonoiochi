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
######################## eval DEM ########################
python eval.py --data_path = /YourDataPath \
               --dataset = AwA or CUB \
               --train_mode = att, word or fusion
"""
import numpy as np

import mindspore.nn as nn
from mindspore import context
from mindspore import load_checkpoint

from src.dataset import dataset_AwA, dataset_CUB
from src.utils import acc_cfg, backbone_cfg, ckpt_file_path_cfg, param_cfg, withlosscell_cfg
from src.demnet import MyTrainOneStepCell, MyWithLossCell
from src import kNN
from src import kNN_cosine
from src.set_parser import set_parser

def compute_accuracy_att(test_att_0, test_visual_0, test_id_0, test_label_0):
    att_pred_0 = net(test_att_0)
    outpred = [0] * num
    test_label_0 = test_label_0.astype("float32")
    for i in range(num):
        outputLabel = kNN.kNNClassify(test_visual_0[i, :], att_pred_0.asnumpy(), test_id_0, 1)
        outpred[i] = outputLabel
    outpred = np.array(outpred)
    acc_0 = np.equal(outpred, test_label_0).mean()
    return acc_0

def compute_accuracy_word(test_word_0, test_visual_0, test_id_0, test_label_0):
    word_pred_0 = net(test_word_0)
    outpred = [0] * num
    test_label_0 = test_label_0.astype("float32")
    for i in range(num):
        outputLabel = kNN_cosine.kNNClassify(test_visual_0[i, :], word_pred_0.asnumpy(), test_id_0, 1)
        outpred[i] = outputLabel
    outpred = np.array(outpred)
    acc_0 = np.equal(outpred, test_label_0).mean()
    return acc_0

def compute_accuracy_fusion(test_att_0, test_word_0, test_visual_0, test_id_0, test_label_0):
    fus_pred_0 = net(test_att_0, test_word_0)
    outpred = [0] * num
    test_label_0 = test_label_0.astype("float32")
    for i in range(num):
        outputLabel = kNN_cosine.kNNClassify(test_visual_0[i, :], fus_pred_0.asnumpy(), test_id_0, 1)
        outpred[i] = outputLabel
    outpred = np.array(outpred)
    acc_0 = np.equal(outpred, test_label_0s).mean()
    return acc_0

if __name__ == "__main__":
    # Set graph mode and device id
    args = set_parser()
    context.set_context(mode=context.PYNATIVE_MODE, \
                        device_target=args.device_target, \
                        device_id=args.device_id)

    # Loading datasets and iterators
    if args.dataset == 'AwA':
        train_x, train_att, train_word, \
        test_x, test_att, test_word, \
        test_label, test_id = dataset_AwA(args.data_path)
    elif args.dataset == 'CUB':
        train_att, train_x, \
        test_x, test_att, \
        test_label, test_id = dataset_CUB(args.data_path)

    # Initialize parameters
    num = acc_cfg(args)
    lr, weight_decay, clip_param = param_cfg(args)
    ckpt_path_root = args.ckpt_path_root
    ckpt_path_dataset, ckpt_path_mode = ckpt_file_path_cfg(args)

    # Build network
    net = backbone_cfg(args)
    loss_fn = nn.MSELoss(reduction='mean')
    optim = nn.Adam(net.trainable_params(), lr, weight_decay)
    MyWithLossCell = withlosscell_cfg(args)
    loss_net = MyWithLossCell(net, loss_fn)
    train_net = MyTrainOneStepCell(loss_net, optim)

    ckpt_file_name = ckpt_path_root + '/train_' \
                     + ckpt_path_dataset + '_' \
                     + ckpt_path_mode + '.ckpt'
    print("============== Starting Evaluating ==============")
    if args.train_mode == 'att':
        load_checkpoint(ckpt_file_name, net)
        acc = compute_accuracy_att(test_att, test_x, test_id, test_label)
        print('accuracy _', args.dataset, '_', args.train_mode, "=", acc)
    elif args.train_mode == 'word':
        load_checkpoint(ckpt_file_name, net)
        acc = compute_accuracy_word(test_word, test_x, test_id, test_label)
        print('accuracy _', args.dataset, '_', args.train_mode, "=", acc)

    elif args.train_mode == 'fusion':
        load_checkpoint(ckpt_file_name, net)
        acc = compute_accuracy_fusion(test_att, test_word, test_x, test_id, test_label)
        print('accuracy _', args.dataset, '_', args.train_mode, "=", acc)
        