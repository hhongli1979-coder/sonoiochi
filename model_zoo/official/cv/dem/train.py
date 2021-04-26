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
import numpy as np

import mindspore.nn as nn
from mindspore import context
from mindspore import save_checkpoint

from src.dataset import dataset_AwA, data_iterator_AwA, dataset_CUB, data_iterator_CUB
from src.demnet import MyTrainOneStepCell, MyWithLossCell
from src import kNN
from src import kNN_cosine
from src.set_parser import set_parser
from src.utils import acc_cfg, backbone_cfg, ckpt_file_path_cfg, param_cfg, withlosscell_cfg, save_min_acc_cfg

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
    acc_0 = np.equal(outpred, test_label_0).mean()
    return acc_0

if __name__ == "__main__":
    # Set graph mode, device id
    args = set_parser()
    context.set_context(mode=context.PYNATIVE_MODE, \
                        device_target=args.device_target, \
                        device_id=args.device_id)

    # Loading datasets and iterators
    if args.dataset == 'AwA':
        train_x, train_att, train_word, \
        test_x, test_att, test_word, \
        test_label, test_id = dataset_AwA(args.data_path)
        iter_ = data_iterator_AwA(train_x, train_att, train_word, batch_size=64, mode=args.train_mode)
    elif args.dataset == 'CUB':
        train_att, train_x, \
        test_x, test_att, \
        test_label, test_id = dataset_CUB(args.data_path)
        iter_ = data_iterator_CUB(train_x, train_att, batch_size=100, mode=args.train_mode)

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

    start = time.time()
    acc_max = 0
    ckpt_file_name = ckpt_path_root + '/train_' \
                     + ckpt_path_dataset + '_' \
                     + ckpt_path_mode + '.ckpt'
    one_round_step = args.one_round_step
    all_round_step = args.all_round_step
    save_min_acc = save_min_acc_cfg(args)
    print("============== Starting Training ==============")
    if args.train_mode == 'att':
        for j in range(all_round_step):
            att_batch_val, visual_batch_val = next(iter_)
            loss = loss_net(att_batch_val, visual_batch_val)
            out = train_net(att_batch_val, visual_batch_val)
            if j % one_round_step == 0:
                acc = compute_accuracy_att(test_att, test_x, test_id, test_label)
                if acc > acc_max:
                    acc_max = acc
                    if acc_max > save_min_acc:
                        save_checkpoint(net, ckpt_file_name)
                print("\nstep:", j, '/', all_round_step)
                print("loss:", loss)
                end = time.time()
                print("total time:", end - start)

    elif args.train_mode == 'word':
        for j in range(all_round_step):
            word_batch_val, visual_batch_val = next(iter_)
            loss = loss_net(word_batch_val, visual_batch_val)
            out = train_net(word_batch_val, visual_batch_val)
            if j % one_round_step == 0:
                acc = compute_accuracy_word(test_word, test_x, test_id, test_label)
                if acc > acc_max:
                    acc_max = acc
                    if acc_max > save_min_acc:
                        save_checkpoint(net, ckpt_file_name)
                print("\nstep:", j, '/', all_round_step)
                print("loss:", loss)
                end = time.time()
                print("total time:", end - start)

    elif args.train_mode == 'fusion':
        for j in range(all_round_step):
            att_batch_val, word_batch_val, visual_batch_val = next(iter_)
            loss = loss_net(att_batch_val, word_batch_val, visual_batch_val)
            out = train_net(att_batch_val, word_batch_val, visual_batch_val)
            if j % one_round_step == 0:
                acc = compute_accuracy_fusion(test_att, test_word, test_x, test_id, test_label)
                if acc > acc_max:
                    acc_max = acc
                    if acc_max > save_min_acc:
                        save_checkpoint(net, ckpt_file_name)
                print("\nstep:", j, '/', all_round_step)
                print("loss:", loss)
                end = time.time()
                print("total time:", end - start)
                