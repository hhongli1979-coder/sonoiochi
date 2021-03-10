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
##############test googlenet example on cifar10#################
python eval.py
"""
import argparse
import numpy as np
import mindspore.nn as nn
from mindspore import context
from mindspore.nn.optim.momentum import Momentum
from mindspore.train.model import Model
from mindspore.train.serialization import load_checkpoint, load_param_into_net
from mindspore.common import set_seed
from mindspore import ops


from src.config import cifar_cfg, imagenet_cfg
from src.dataset import create_dataset_cifar10, create_dataset_imagenet

from src import spnasnet
from src.CrossEntropySmooth import CrossEntropySmooth

set_seed(1)

parser = argparse.ArgumentParser(description='googlenet')
parser.add_argument('--dataset_name', type=str, default='cifar10', choices=['imagenet', 'cifar10'],
                    help='dataset name.')
parser.add_argument(
    "-g",
    "--graph",
    dest="graph",
    action="store_false",
    help="GRAPH_MODE or PYNATIVE_MODE ",
)
parser.add_argument(
    '--filter_prefix',
    type=str,
    default='zjut',
    help='filter_prefix name.'
)
parser.add_argument('--arch', type=str, default='SPNASNet',
                    help='architecture name.')
parser.add_argument('--device_id', type=int, default=None, help='device id of GPU or Ascend. (Default: None)')

parser.add_argument('--checkpoint_path', type=str, default=None, help='Checkpoint file path')
args_opt = parser.parse_args()

if __name__ == '__main__':

    if args_opt.dataset_name == 'cifar10':
        cfg = cifar_cfg
        dataset = create_dataset_cifar10(cfg.data_path, 1, False)
        loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
        net = spnasnet.get_spnasnet(num_classes=cfg.num_classes)
        net.update_parameters_name(args_opt.filter_prefix)
        # opt = Momentum(filter(lambda x: x.requires_grad, net.get_parameters()), 0.01, cfg.momentum,
        #                weight_decay=cfg.weight_decay)
        opt = Momentum(net.get_parameters(), 0.01, cfg.momentum,
                       weight_decay=cfg.weight_decay)
        model = Model(net, loss_fn=loss, optimizer=opt, metrics={'acc'})

    elif args_opt.dataset_name == "imagenet":
        cfg = imagenet_cfg
        dataset = create_dataset_imagenet(cfg.val_data_path, 1, False)
        if not cfg.use_label_smooth:
            cfg.label_smooth_factor = 0.0
        loss = CrossEntropySmooth(sparse=True, reduction="mean",
                                  smooth_factor=cfg.label_smooth_factor, num_classes=cfg.num_classes)
        net = spnasnet.get_spnasnet(num_classes=cfg.num_classes)
        net.update_parameters_name(args_opt.filter_prefix)
        # model = Model(net, loss_fn=loss, metrics={'top_1_accuracy', 'top_5_accuracy'})
        model = Model(net, loss_fn=loss, metrics={'acc'})

    else:
        raise ValueError("dataset is not support.")

    device_target = cfg.device_target
    if args_opt.graph:
        context.set_context(mode=context.GRAPH_MODE, device_target=cfg.device_target)
    else:
        context.set_context(mode=context.PYNATIVE_MODE, device_target=cfg.device_target)
    if device_target == "Ascend":
        context.set_context(device_id=cfg.device_id)

    if args_opt.checkpoint_path is not None:
        param_dict = load_checkpoint(args_opt.checkpoint_path, filter_prefix=args_opt.filter_prefix)
        print("load checkpoint from [{}].".format(args_opt.checkpoint_path))
    else:
        param_dict = load_checkpoint(cfg.checkpoint_path)
        print("load checkpoint from [{}].".format(cfg.checkpoint_path))

    load_param_into_net(net, param_dict)
    net.set_train(False)


    def naive_arg_topK(matrix, K, axis=-1):
        """
        perform topK based on np.argsort
        :param matrix: to be sorted
        :param K: select and sort the top K items
        :param axis: dimension to be sorted.
        :return:
        """
        full_sort = np.argsort(matrix, axis=axis)
        return full_sort.take(np.arange(K), axis=axis)

    ops = ops.ReduceSum(keep_dims=True)
    softmax_op = nn.Softmax(axis=-1)
    batch_num = 0
    top1 = 0.
    top5 = 0.
    for data in dataset:
        batch_num += 1
        # if batch_num%100==0:
        print(f'batch_num : {batch_num}')
        batch_data = data[0]
        batch_label = data[1]
        batch_results = softmax_op(model.predict(batch_data)).asnumpy()
        batch_label = batch_label.asnumpy()
        batch_size = batch_label.shape[0]
        TOP1 = naive_arg_topK(batch_results, 1)
        TOP5 = naive_arg_topK(batch_results, 5)
        top1 = np.sum(np.reshape(batch_label, [-1, 1]) == TOP1) + top1
        top5 = np.sum(np.reshape(batch_label, [-1, 1]) == TOP5) + top5



    acc = model.eval(dataset)
    print("accuracy: ", acc)
    print("top1: ", top1/batch_num/batch_size)
    print("top5: ", top5/batch_num/batch_size)
