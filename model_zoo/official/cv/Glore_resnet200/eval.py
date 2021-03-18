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
import random
import argparse
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
from mindspore import context
from mindspore import dataset as de
from mindspore import dtype as mstype
from mindspore.train.model import Model
from mindspore.train.serialization import load_checkpoint, load_param_into_net
import numpy as np
from easydict import EasyDict
from src.resnet200 import glore_resnet200
from src.dataset import create_dataset_ImageNet as ImageNet

parser = argparse.ArgumentParser(description='Image classification')
parser.add_argument('--use_glore', type=bool, default=True, help='Enable GloreUnit')
parser.add_argument('--device_target', type=str, default='Ascend', help='Device target')
parser.add_argument('--dataset_path', type=str, default=None,
                    help='Dataset path')
parser.add_argument('--ckpt_path', type=str,
                    default=None,
                    help='if mode is test, must provide path where the trained ckpt file')
args_opt = parser.parse_args()

config = EasyDict({
    "class_num": 1000,
    "batch_size": 128,
    "loss_scale": 1024,
    "momentum": 0.08,
    "weight_decay": 0.0002,
    "epoch_size": 150,
    "pretrain_epoch_size": 0,
    "save_checkpoint": True,
    "save_checkpoint_epochs": 5,
    "keep_checkpoint_max": 10,
    "save_checkpoint_path": "./",
    "warmup_epochs": 0,
    "lr_decay_mode": "poly",
    "lr_init": 0.1,
    "lr_end": 0,
    "lr_max": 0.4
})

random.seed(1)
np.random.seed(1)
de.config.set_seed(1)


class SoftmaxCrossEntropyExpand(nn.Cell):  # pylint: disable=missing-docstring
    def __init__(self, sparse=False):
        super(SoftmaxCrossEntropyExpand, self).__init__()
        self.exp = ops.Exp()
        self.sum = ops.ReduceSum(keep_dims=True)
        self.onehot = ops.OneHot()
        self.on_value = Tensor(1.0, mstype.float32)
        self.off_value = Tensor(0.0, mstype.float32)
        self.div = ops.RealDiv()
        self.log = ops.Log()
        self.sum_cross_entropy = ops.ReduceSum(keep_dims=False)
        self.mul = ops.Mul()
        self.mul2 = ops.Mul()
        self.mean = ops.ReduceMean(keep_dims=False)
        self.sparse = sparse
        self.max = ops.ReduceMax(keep_dims=True)
        self.sub = ops.Sub()
        self.eps = Tensor(1e-24, mstype.float32)

    def construct(self, logit, label):  # pylint: disable=missing-docstring
        logit_max = self.max(logit, -1)
        exp = self.exp(self.sub(logit, logit_max))
        exp_sum = self.sum(exp, -1)
        softmax_result = self.div(exp, exp_sum)
        if self.sparse:
            label = self.onehot(label, ops.shape(logit)[1], self.on_value, self.off_value)

        softmax_result_log = self.log(softmax_result + self.eps)
        loss = self.sum_cross_entropy((self.mul(softmax_result_log, label)), -1)
        loss = self.mul2(ops.scalar_to_array(-1.0), loss)
        loss = self.mean(loss, -1)

        return loss


def test(ckpt_path):
    target = args_opt.device_target
    # init context
    device_id = 1
    context.set_context(mode=context.GRAPH_MODE,
                        device_target=target,
                        save_graphs=False,
                        device_id=device_id)

    # dataset

    predict_data = ImageNet(dataset_path=args_opt.dataset_path, do_train=False, repeat_num=1,
                            batch_size=config.batch_size, target=target)
    step_size = predict_data.get_dataset_size()
    if step_size == 0:
        raise ValueError("Please check dataset size > 0 and batch_size <= dataset size")

    # define net
    net = glore_resnet200(class_num=config.class_num, use_glore=args_opt.use_glore)

    # load checkpoint
    param_dict = load_checkpoint(ckpt_path)
    load_param_into_net(net, param_dict)

    # define loss, model
    loss = SoftmaxCrossEntropyExpand(sparse=True)
    model = Model(net, loss_fn=loss, metrics={'top_1_accuracy', 'top_5_accuracy'})
    acc = model.eval(predict_data)
    print("==============Acc: {} ==============".format(acc))


if __name__ == '__main__':
    path = args_opt.ckpt_path
    test(path)
