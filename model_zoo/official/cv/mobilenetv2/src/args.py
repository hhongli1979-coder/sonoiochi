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

import argparse

def launch_parse_args():
    launch_parser = argparse.ArgumentParser(description="mindspore distributed training launch helper utilty that will spawn up multiple distributed processes")
    launch_parser.add_argument('--platform', type=str, default="Ascend", choices=("Ascend", "GPU", "CPU"), help='run platform, only support GPU, CPU and Ascend')
    launch_parser.add_argument("--nproc_per_node", type=int, default=1, choices=(0,1,2,3,4,5,6,7), help="The number of processes to launch on each node, for D training, this is recommended to be set to the number of D in your system so that each process can be bound to a single D.")
    launch_parser.add_argument("--visible_devices", type=str, default="0,1,2,3,4,5,6,7", help="will use the visible devices sequentially")
    launch_parser.add_argument("--hccl_config_path", type=str, default=None, help="The hccl config file to set ascend for D training, this is recommended to be set when use Ascend platform")
    launch_parser.add_argument("--training_script", type=str, default="./train.py", help="The full path to the single D training program/script to be launched in parallel, followed by all the arguments for the training script")

    launch_args, unknown = launch_parser.parse_known_args()
    launch_args.training_script_args = unknown
    launch_args.training_script_args += ["--platform" ,launch_args.platform]
    return launch_args

def train_parse_args():
    train_parser = argparse.ArgumentParser(description='Image classification')
    train_parser.add_argument('--dataset_path', type=str, required=True, help='Dataset path')
    train_parser.add_argument('--platform', type=str, default="Ascend", choices=("Ascend", "GPU", "CPU"), help='run platform, only support GPU, CPU and Ascend')
    train_parser.add_argument('--checkpoint_path', type=str, default=None, help='the path of checkpoint file to eval')
    train_parser.add_argument('--num_classes', type=int, default=1000, help='the classes number of image classification')
    train_parser.add_argument('--image_height', type=int, default=224, help='the height of image')
    train_parser.add_argument('--image_width', type=int, default=224, help='the width of image')
    train_parser.add_argument('--batch_size', type=int, default=128, help='the image num of every step in training process')
    train_parser.add_argument('--epoch_size', type=int, default=200, help='the count of whole dataset to be trained ')
    train_parser.add_argument('--momentum', type=float, default=0.9, help='optimizer args')
    train_parser.add_argument('--weight_decay', type=float, default=4e-5, help='trainable params decay weight')
    train_parser.add_argument('--label_smooth', type=float, default=0.1, help='label smooth used in loss computation')
    train_parser.add_argument('--loss_scale', type=int, default=1024, help='run platform')
    train_parser.add_argument('--save_checkpoint', type=bool, default=True, help='if to save checkpoint file or not')
    train_parser.add_argument('--save_checkpoint_epochs', type=int, default=1, help='how many epochs to save ckpoint file')
    train_parser.add_argument('--keep_checkpoint_max', type=int, default=200, help='the max of checkpoint count to save')
    train_parser.add_argument('--save_checkpoint_path', type=str, default="./checkpoint", help='file path to save checkpoint file')

    train_args = train_parser.parse_args()

    if train_args.platform == "Ascend":
        train_parser.add_argument('--lr', type=float, default=0.4, help='learning rate')
        train_parser.add_argument('--warmup_epochs', type=float, default=4, help='warmup_epochs after load pretrained model')

    elif train_args.platform in ("CPU", "GPU"):
        train_parser.add_argument('--lr', type=float, default=0.8, help='learning rate')
        train_parser.add_argument('--warmup_epochs', type=float, default=0, help='warmup_epochs after load pretrained model')

    train_args = train_parser.parse_args()
    return train_args

def eval_parse_args():
    eval_parser = argparse.ArgumentParser(description='Image classification')
    eval_parser.add_argument('--platform', type=str, default="Ascend", choices=("Ascend", "GPU", "CPU"), help='run platform, only support GPU, CPU and Ascend')
    eval_parser.add_argument('--dataset_path', type=str, required=True, help='Dataset path')
    eval_parser.add_argument('--checkpoint_path', type=str, default=None, help='the path of checkpoint file to eval')
    eval_parser.add_argument('--num_classes', type=int, default=1000, help='the classes number of image classification')
    eval_parser.add_argument('--image_height', type=int, default=224, help='the height of image')
    eval_parser.add_argument('--image_width', type=int, default=224, help='the width of image')
    eval_parser.add_argument('--batch_size', type=int, default=150, help='the image num of every step in training process')
    eval_args = eval_parser.parse_args()
    return eval_args