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
"""misc functions for program"""
import os

import numpy as np
from mindspore import context
import mindspore.nn as nn
from mindspore import ops, Tensor, Parameter
from mindspore.communication.management import init, get_rank
from mindspore.context import ParallelMode
from mindspore.train.serialization import load_checkpoint, load_param_into_net

from src import models, data
from src.data.data_utils.moxing_adapter import sync_data
from src.trainers import TrainClipGrad


def set_device(args):
    """Set device and ParallelMode(if device_num > 1)"""
    rank = 0
    # set context and device
    device_target = args.device_target
    device_num = int(os.environ.get("DEVICE_NUM", 1))

    if device_target == "Ascend":
        if device_num > 1:
            context.set_context(device_id=int(os.environ["DEVICE_ID"]))
            init(backend_name='hccl')
            context.reset_auto_parallel_context()
            context.set_auto_parallel_context(device_num=device_num, parallel_mode=ParallelMode.DATA_PARALLEL,
                                              gradients_mean=True)
            context.set_auto_parallel_context(all_reduce_fusion_config=[1, 8, 16, 32, 56, 174, 217, 300, 325, 350, 375, 400, 420])  # lqk

            # context.set_auto_parallel_context(pipeline_stages=2, full_batch=True)

            rank = get_rank()
        else:
            context.set_context(device_id=args.device_id)
    elif device_target == "GPU":
        if device_num > 1:
            init(backend_name='nccl')
            context.reset_auto_parallel_context()
            context.set_auto_parallel_context(device_num=device_num, parallel_mode=ParallelMode.DATA_PARALLEL,
                                              gradients_mean=True)
            rank = get_rank()
        else:
            context.set_context(device_id=args.device_id)
    else:
        raise ValueError("Unsupported platform.")

    return rank


def get_dataset(args, training=True):
    """"Get model according to args.set"""
    print(f"=> Getting {args.set} dataset")
    dataset = getattr(data, args.set)(args, training)

    return dataset


def get_model(args):
    """"Get model according to args.arch"""
    print("==> Creating model '{}'".format(args.arch))
    model = models.__dict__[args.arch](args)

    return model


def pretrained(args, model):
    """"Load pretrained weights if args.pretrained is given"""
    if args.run_modelarts:
        print('Download data.')
        local_data_path = '/cache/weight'
        name = args.pretrained.split('/')[-1]
        path = f"/".join(args.pretrained.split("/")[:-1])
        sync_data(path, local_data_path, threads=128)
        args.pretrained = os.path.join(local_data_path, name)
        print("=> loading pretrained weights from '{}'".format(args.pretrained))
        param_dict = load_checkpoint(args.pretrained)
        for key, value in param_dict.copy().items():
            if 'head' in key:
                if value.shape[0] != args.num_classes:
                    print(f'==> removing {key} with shape {value.shape}')
                    param_dict.pop(key)
        load_param_into_net(model, param_dict)
    elif os.path.isfile(args.pretrained):
        print("=> loading pretrained weights from '{}'".format(args.pretrained))
        param_dict = load_checkpoint(args.pretrained)
        for key, value in param_dict.copy().items():
            if 'head' in key:
                if value.shape[0] != args.num_classes:
                    print(f'==> removing {key} with shape {value.shape}')
                    param_dict.pop(key)
        load_param_into_net(model, param_dict)
    else:
        print("=> no pretrained weights found at '{}'".format(args.pretrained))


def get_train_one_step(args, net_with_loss, optimizer):
    """get_train_one_step cell"""
    if args.is_dynamic_loss_scale:
        print(f"=> Using DynamicLossScaleUpdateCell")
        scale_sense = nn.wrap.loss_scale.DynamicLossScaleUpdateCell(loss_scale_value=2 ** 24, scale_factor=2,
                                                                    scale_window=2000)
    else:
        print(f"=> Using FixedLossScaleUpdateCell, loss_scale_value:{args.loss_scale}")
        scale_sense = nn.wrap.FixedLossScaleUpdateCell(loss_scale_value=args.loss_cale)
    net_with_loss = TrainClipGrad(net_with_loss, optimizer, scale_sense=scale_sense,
                                  clip_global_norm_value=args.clip_global_norm_value,
                                  use_global_norm=True)
    return net_with_loss

def do_relative_position_bias_table(net, param_dict, key):
    print("do_relative_position_bias_table")
    relative_position_bias_table_pretrained = param_dict[key]
    relative_position_bias_table_current = net.parameters_dict()[key]
    L1, nH1 = relative_position_bias_table_pretrained.shape
    L2, nH2 = relative_position_bias_table_current.shape
    if nH1 != nH2:
        print(f"Error in loading {key}, passing......")
    else:
        if L1 != L2:
            print(f"L1 {L1} is not equal to L2 {L2}")
            # bicubic interpolate relative_position_bias_table if not match
            S1 = int(L1 ** 0.5)
            S2 = int(L2 ** 0.5)
            relative_position_bias_table_pretrained = ops.Transpose()(relative_position_bias_table_pretrained, (1, 0))
            relative_position_bias_table_pretrained = relative_position_bias_table_pretrained.reshape(1, nH1, S1, S1)
            relative_position_bias_table_pretrained_resized = nn.ResizeBilinear()(relative_position_bias_table_pretrained,
                                                                                  size=(S2, S2))

            relative_position_bias_table_pretrained_resized = relative_position_bias_table_pretrained_resized.reshape(nH2, L2)
            relative_position_bias_table_pretrained_resized = ops.Transpose()(relative_position_bias_table_pretrained_resized, (1,0))
            param_dict[key] = Parameter(relative_position_bias_table_pretrained_resized)

def do_absolute_pos_embed(net, param_dict, key):
    print("do_absolute_pos_embed")
    absolute_pos_embed_pretrained = param_dict[key]
    absolute_pos_embed_current = net.parameters_dict()[key]
    _, L1, C1 = absolute_pos_embed_pretrained.shape
    _, L2, C2 = absolute_pos_embed_current.shape
    if C1 != C1:
        print(f"Error in loading {key}, passing......")
    else:
        if L1 != L2:
            print(f"L1 {L1} is not equal to L2 {L2}")
            S1 = int(L1 ** 0.5)
            S2 = int(L2 ** 0.5)
            absolute_pos_embed_pretrained = absolute_pos_embed_pretrained.reshape(-1, S1, S1, C1)
            absolute_pos_embed_pretrained = ops.Transpose(absolute_pos_embed_pretrained, (0, 3, 1, 2))
            absolute_pos_embed_pretrained_resized = nn.ResizeBilinear()(absolute_pos_embed_pretrained, size=(S2, S2))
            absolute_pos_embed_pretrained_resized = ops.Transpose()(absolute_pos_embed_pretrained_resized, (0, 2, 3, 1))
            absolute_pos_embed_pretrained_resized = absolute_pos_embed_pretrained_resized.reshape(1, 2)
            param_dict[key] = Parameter(absolute_pos_embed_pretrained_resized)

def zero_weight(shape):
    zeros = np.zeros(shape).astype(np.float32)
    return Tensor(zeros)

def do_head_bias(args, net, param_dict, key):
    print("do_head_bias")
    head_bias_pretrained = param_dict[key]
    Nc1 = head_bias_pretrained.shape[0]
    Nc2 = net.head.bias.shape[0]
    if (Nc1 != Nc2):
        if Nc1 == 21841 and Nc2 == 1000:
            print("loading ImageNet-22K weight to ImageNet-1K ......")
            map22kto1k_path = args.map22kto1k_path
            with open(map22kto1k_path) as f:
                map22kto1k = f.readlines()
            map22kto1k = [int(id22k.strip()) for id22k in map22kto1k]
            param_dict['head.weight'] = Parameter(param_dict['head.weight'][map22kto1k, :])
            param_dict['head.bias'] = Parameter(param_dict['head.bias'][map22kto1k])
        else:
            bias_value = net.head.bias.data
            weight_value = net.head.weight.data
            net.head.bias.set_data(zero_weight(bias_value.asnumpy().shape))
            net.head.bias.set_data(zero_weight(weight_value.asnumpy().shape))
            del param_dict['head.weight']
            del param_dict['head.bias']
            print(f"Error in loading classifier head, re-init classifier head to 0")


def finetune(args, net):
    param_dict = load_checkpoint(args.finetune_model)
    for key in list(param_dict.keys()):
        if key.endswith("relative_position_index"):
            print("start del1:", key)
            del param_dict[key]
        elif key.endswith("relative_coords_table"):
            print("start del2:", key)
            del param_dict[key]
        elif key.endswith("attn_mask"):
            print("start del3:", key)
            del param_dict[key]
        elif key.endswith("relative_position_bias_table"):
            do_relative_position_bias_table(net, param_dict, key)
        elif key.endswith("absolute_pos_embed"):
            do_absolute_pos_embed(net, param_dict, key)
        elif key == "head.bias":
            do_head_bias(args, net, param_dict, key)
    load_param_into_net(net, param_dict)
    print(f"=> loaded successfully")
