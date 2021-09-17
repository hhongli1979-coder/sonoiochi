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
"""Inference Interface"""
import sys
import os
import argparse

from mindspore.train.model import Model
from mindspore.train.serialization import load_checkpoint, load_param_into_net
from mindspore.nn import Loss, Top1CategoricalAccuracy, Top5CategoricalAccuracy
from mindspore import context

from src.dataset import create_dataset_val
from src.utils import count_params
from src.loss import LabelSmoothingCrossEntropy
from ISyNet.model import ISyNet

PARSER = argparse.ArgumentParser(description='Evaluation')
PARSER.add_argument('--data_path', type=str, default='/home/dataset/imagenet_jpeg/',
                    metavar='DIR', help='path to dataset')
PARSER.add_argument('--num-classes', type=int, default=1000, metavar='N',
                    help='number of label classes (default: 1000)')
PARSER.add_argument('--smoothing', type=float, default=0.1,
                    help='label smoothing (default: 0.1)')
PARSER.add_argument('-b', '--batch-size', type=int, default=32, metavar='N',
                    help='input batch size for training (default: 32)')
PARSER.add_argument('-j', '--workers', type=int, default=4, metavar='N',
                    help='how many training processes to use (default: 1)')
PARSER.add_argument('--ckpt', type=str, default=None,
                    help='model checkpoint to load')
PARSER.add_argument('--GPU', action='store_true', default=True,
                    help='Use GPU for training (default: True)')
PARSER.add_argument('--dataset_sink', action='store_true', default=True)
PARSER.add_argument('--deviceid', type=int, default=-1, metavar='N',
                    help='deviceid for train')
PARSER.add_argument('--jsonFile', type=str, default="/home/nas/git/backboneSearch/archsDataset/jsonArch_916.json",
                    help='json architecture description')
PARSER.add_argument('--input_size', type=int, default=224, metavar='N',
                    help='input_size')
PARSER.add_argument('--ema', type=int, default=0, metavar='N',
                    help='use ema')
PARSER.add_argument('--weight_standardization', type=int, default=0, metavar='N',
                    help='weight standardization')
PARSER.add_argument('--lastBN', type=int, default=0, metavar='N',
                    help='lastBN')


def main():
    """Main entrance for training"""
    args = PARSER.parse_args()
    print(sys.argv)

    context.set_context(mode=context.PYNATIVE_MODE)

    if args.GPU:
        context.set_context(device_target='GPU')
        if args.deviceid >= 0:
            context.set_context(device_id=args.deviceid)

    # parse model argument
    net = ISyNet(num_classes=args.num_classes,
                 json_arch_file_backbone=args.jsonFile,
                 dropout=0,
                 weight_standardization=args.weight_standardization,
                 last_bn=args.lastBN)

    print("Total number of parameters:", count_params(net))

    input_size = args.input_size
    val_data_url = os.path.join(args.data_path, 'val')
    val_dataset = create_dataset_val(args.batch_size,
                                     val_data_url,
                                     workers=args.workers,
                                     distributed=False,
                                     input_size=input_size)

    loss = LabelSmoothingCrossEntropy(smooth_factor=args.smoothing,
                                      num_classes=args.num_classes)

    loss.add_flags_recursive(fp32=True, fp16=False)
    eval_metrics = {'Validation-Loss': Loss(),
                    'Top1-Acc': Top1CategoricalAccuracy(),
                    'Top5-Acc': Top5CategoricalAccuracy()}

    ckpt = load_checkpoint(args.ckpt)
    load_param_into_net(net, ckpt)
    net.set_train(False)

    model = Model(net, loss, metrics=eval_metrics)

    metrics = model.eval(val_dataset, dataset_sink_mode=False)
    print(metrics)


if __name__ == '__main__':
    main()
