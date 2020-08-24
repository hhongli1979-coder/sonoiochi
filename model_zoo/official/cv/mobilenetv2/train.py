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
import time
import argparse
import random
import numpy as np

from mindspore import context
from mindspore import Tensor
from mindspore import nn
from mindspore.parallel._auto_parallel_context import auto_parallel_context
from mindspore.nn.optim.momentum import Momentum
from mindspore.nn.loss import SoftmaxCrossEntropyWithLogits
from mindspore.nn.loss.loss import _Loss
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.common import dtype as mstype
from mindspore.train.model import Model, ParallelMode
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, Callback
from mindspore.train.loss_scale_manager import FixedLossScaleManager
from mindspore.train.serialization import load_checkpoint, load_param_into_net
# from mindspore.communication.management import init, get_rank
from mindspore.communication.management import get_rank
import mindspore.dataset.engine as de

from src.dataset import create_dataset
from src.lr_generator import get_lr
# from src.config import config_ascend, config_gpu
from src.config import set_config
from src.mobilenetV2 import mobilenet_v2
from src.args import train_parse_args
from src.models import model_fine_tune
from src.utils import switch_precision, set_context, config_ckpoint, init_device

random.seed(1)
np.random.seed(1)
de.config.set_seed(1)


class CrossEntropyWithLabelSmooth(_Loss):
    """
    CrossEntropyWith LabelSmooth.

    Args:
        smooth_factor (float): smooth factor, default=0.
        num_classes (int): num classes

    Returns:
        None.

    Examples:
        >>> CrossEntropyWithLabelSmooth(smooth_factor=0., num_classes=1000)
    """

    def __init__(self, smooth_factor=0., num_classes=1000):
        super(CrossEntropyWithLabelSmooth, self).__init__()
        self.onehot = P.OneHot()
        self.on_value = Tensor(1.0 - smooth_factor, mstype.float32)
        self.off_value = Tensor(1.0 * smooth_factor /
                                (num_classes - 1), mstype.float32)
        self.ce = nn.SoftmaxCrossEntropyWithLogits()
        self.mean = P.ReduceMean(False)
        self.cast = P.Cast()

    def construct(self, logit, label):
        one_hot_label = self.onehot(self.cast(label, mstype.int32), F.shape(logit)[1],
                                    self.on_value, self.off_value)
        out_loss = self.ce(logit, one_hot_label)
        out_loss = self.mean(out_loss, 0)
        return out_loss

if __name__ == '__main__':
    
    args_opt = train_parse_args()
    config = set_config(args_opt)
    set_context(args_opt, config)
    
    init_device(config)

    # define network
    net = mobilenet_v2(num_classes=args_opt.num_classes, platform=args_opt.platform)

    print("train args: ", args_opt, "\ncfg: ", config)
    if args_opt.platform=="Ascend":
        print("parallel args: rank_id {}, device_id {}, rank_size {}".format(config.rank_id, config.device_id, config.rank_size))
        switch_precision(net, mstype.float16)

    # resume
    model_fine_tune(net, args_opt.pretrain_checkpoint_path)

    # define loss
    if args_opt.label_smooth > 0:
        loss = CrossEntropyWithLabelSmooth(
            smooth_factor=args_opt.label_smooth, num_classes=args_opt.num_classes)
    else:
        loss = SoftmaxCrossEntropyWithLogits(
            is_grad=False, sparse=True, reduction='mean')

    # define dataset
    epoch_size = args_opt.epoch_size
    dataset = create_dataset(args = args_opt,
                            do_train=True,
                            repeat_num=1)

    step_size = dataset.get_dataset_size()
    
    # define optimizer
    loss_scale = FixedLossScaleManager(
        args_opt.loss_scale, drop_overflow_update=False)
    lr = Tensor(get_lr(global_step=0,
                        lr_init=0,
                        lr_end=0,
                        lr_max=args_opt.lr,
                        warmup_epochs=args_opt.warmup_epochs,
                        total_epochs=epoch_size,
                        steps_per_epoch=step_size))
    opt = Momentum(filter(lambda x: x.requires_grad, net.get_parameters()), lr, args_opt.momentum,
                    args_opt.weight_decay, args_opt.loss_scale)
    # define model
    model = Model(net, loss_fn=loss, optimizer=opt, loss_scale_manager=loss_scale)
                
    cb = config_ckpoint(args_opt, config, lr, step_size)

    # begin train
    model.train(epoch_size, dataset, callbacks=cb)