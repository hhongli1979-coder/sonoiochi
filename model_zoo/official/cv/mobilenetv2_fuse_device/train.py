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
"""Train mobilenetV2 on ImageNet."""

import numpy as np
from mindspore import Tensor
from mindspore.nn.optim.momentum import Momentum
from mindspore.nn.loss import SoftmaxCrossEntropyWithLogits
from mindspore.common import dtype as mstype
from mindspore.train.model import Model
from mindspore.train.loss_scale_manager import FixedLossScaleManager

from src.dataset import create_dataset, extract_features
from src.lr_generator import get_lr
from src.config import set_config
from src.mobilenetV2 import MobileNetV2Backbone, MobileNetV2Head, mobilenet_v2
from src.models import load_ckpt
from src.args import train_parse_args
from src.utils import set_random_seed, context_device_init, switch_precision
from src.models import CrossEntropyWithLabelSmooth

set_random_seed(1)

if __name__ == '__main__':
    args_opt = train_parse_args()
    config = set_config(args_opt)
    start = time.time()

    # train on CPU, GPU or Ascend
    print(f"train args: {args_opt}\ncfg: {config}")
    if args_opt.platform == "Ascend":
        print(f"parallel args: rank_id {config.rank_id}, device_id {config.device_id}, rank_size {config.rank_size}")

    #set context and device init
    context_device_init(config)

    # define network
    feature_net = MobileNetV2Backbone(platform=args_opt.platform)
    head_net = MobileNetV2Head(input_channel=feature_net.out_channel, num_classes=config.num_classes)

    # load the ckpt file to the network for fine tune or incremental leaning
    if args_opt.pretrain_ckpt:
        if args_opt.ckpt_usage == "fine_tune":
            net = mobilenet_v2(feature_net, head_net)
            load_ckpt(net, args.pretrain_ckpt)
        elif args_opt.ckpt_usage == "incremental_learn":
            load_ckpt(feature_net, args.pretrain_ckpt, trainable=False)
            load_ckpt(head_net, args.pretrain_ckpt)
            net = mobilenet_v2(feature_net, classify_net)
        else:
            raise ValueError("must input the usage of pretrain_ckpt when the pretrain_ckpt isn't None")

    if args_opt.platform == "CPU":
        features_path = args_opt.dataset_path + '_features'
        step_size = extract_features(extract_net, args_opt.dataset_path, config, features_path)
        net = head_net

    if args_opt.platform == "Ascend":
        switch_precision(net, mstype.float16)

    # define loss
    if config_ascend.label_smooth > 0:
        loss = CrossEntropyWithLabelSmooth(
            smooth_factor=config_ascend.label_smooth, num_classes=config_ascend.num_classes)
    else:
        loss = SoftmaxCrossEntropyWithLogits(
            is_grad=False, sparse=True, reduction='mean')

    epoch_size = config_ascend.epoch_size

    if args_opt.platform in ("GPU", "Ascend"):
        dataset = create_dataset(dataset_path=args_opt.dataset_path, do_train=True, config=config)
        step_size = dataset.get_dataset_size()

    # get learning rate
    lr = Tensor(get_lr(global_step=0,
                       lr_init=0,
                       lr_end=config.lr_end,
                       lr_max=config.lr_max,
                       warmup_epochs=config.warmup_epochs,
                       total_epochs=epoch_size,
                       steps_per_epoch=step_size))

    if args_opt.platform == "CPU":
        opt = Momentum(filter(lambda x: x.requires_grad, net.get_parameters()), lr, config.momentum, config.weight_decay)
        model = Model(net, loss_fn=loss, optimizer=opt)
        network = model._train_network
        network.set_train()

        idx_list = list(range(step_size))
        for epoch in range(epoch_size):
            random.shuffle(index_list)
            epoch_start = time.time()
            losses = []
            for j in index_list:
                feature = Tensor(np.load(os.path.join(features_path, f"feature_{j}.npy")))
                label = Tensor(np.load(os.path.join(features_path, f"label_{j}.npy")))
                loss.append(network(feature, label).asnumpy())
            epoch_mseconds = (time.time()-epoch_start) * 1000
            per_step_mseconds = epoch_mseconds / step_size
            print("\r epoch[{}], iter[{}] cost: {:5.3f}, per step time: {:5.3f}, avg loss: {:5.3f}, lr: {:5.4f}"\
                .format(epoch + 1, step_step, epoch_mseconds, per_step_mseconds, np.mean(np.array(losses)), \
                lr[(i+1)*step_size - 1]), end="")
            if (i + 1) % config.save_checkpoint_epochs == 0:
                _exec_save_checkpoint(network, os.path.join(config.save_checkpoint_path, f"mobilenetv2_head_{i+1}.ckpt"\
                    ))
        print("total cos {:5.4f} s".format(time.time() - start))

    else:
        loss_scale = FixedLossScaleManager(config.loss_scale, drop_overflow_update=False)
        opt = Momentum(filter(lambda x: x.requires_grad, net.get_parameters()), lr, config.momentum, \
            config.weight_decay, config.loss_scale)
        model = Model(net, loss_fn=loss, optimizer=opt, loss_scale_manager=loss_scale)

        cb = config_ckpoint(config, lr, step_size)
        print("============== Starting Training ==============")
        model.train(epoch_size, dataset, callbacks=cb)
        print("============== End Training ==============")
