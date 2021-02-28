"""
Process the test set with the .ckpt model in turn.
"""
import argparse
import os
import mindspore.nn as nn
from mindspore import context
from mindspore.nn.optim.momentum import Momentum
from mindspore.train.model import Model
from mindspore.train.serialization import load_checkpoint, load_param_into_net
from mindspore.common import set_seed

from src.config import cifar_cfg, imagenet_cfg
from src.dataset import create_dataset_cifar10, create_dataset_imagenet

import src.ResNet50_BAM as ResNet_BAM
from src.CrossEntropySmooth import CrossEntropySmooth

set_seed(1)

parser = argparse.ArgumentParser(description='resnet50+bam')
parser.add_argument('--dataset_name', type=str, default='imagenet', choices=['imagenet', 'cifar10'],
                    help='dataset name.')
parser.add_argument('--checkpoint_path', type=str, default='./ckpt_0', help='Checkpoint file path')
args_opt = parser.parse_args()

if __name__ == '__main__':

    if args_opt.dataset_name == 'cifar10':
        cfg = cifar_cfg
        dataset = create_dataset_cifar10(cfg.data_path, 1, False)
        loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
        net = ResNet_BAM.ResidualNet("ImageNet", 50, cfg.num_classes, "BAM")
        opt = Momentum(filter(lambda x: x.requires_grad, net.get_parameters()), 0.01, cfg.momentum,
                       weight_decay=cfg.weight_decay)
        model = Model(net, loss_fn=loss, optimizer=opt, metrics={'acc'})

    elif args_opt.dataset_name == "imagenet":
        cfg = imagenet_cfg
        dataset = create_dataset_imagenet(cfg.val_data_path, 1, False)
        if not cfg.use_label_smooth:
            cfg.label_smooth_factor = 0.0
        loss = CrossEntropySmooth(sparse=True, reduction="mean",
                                  smooth_factor=cfg.label_smooth_factor, num_classes=cfg.num_classes)
        net = ResNet_BAM.ResidualNet("ImageNet", 50, cfg.num_classes, "BAM")
        model = Model(net, loss_fn=loss, metrics={'top_1_accuracy', 'top_5_accuracy'})

    else:
        raise ValueError("dataset is not support.")

    device_target = cfg.device_target
    context.set_context(mode=context.GRAPH_MODE, device_target=cfg.device_target)
    if device_target == "Ascend":
        context.set_context(device_id=cfg.device_id)

    file_list = os.listdir(args_opt.checkpoint_path)
    for filename in file_list:
        de_path = os.path.join(args_opt.checkpoint_path, filename)
        if de_path.endswith('.ckpt'):
            param_dict = load_checkpoint(de_path)
            load_param_into_net(net, param_dict)
            net.set_train(False)

            acc = model.eval(dataset)
            print(f"model {de_path}'s accuracy is {acc}")
