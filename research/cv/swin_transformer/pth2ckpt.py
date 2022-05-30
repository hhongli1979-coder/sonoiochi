# Copyright 2022 Huawei Technologies Co., Ltd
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
python pth2ckpt.py
"""
import torch
import numpy as np
import mindspore.nn as nn
from mindspore.train.serialization import save_checkpoint
from mindspore import Tensor, load_checkpoint, load_param_into_net, export, context
from mindspore import ops
from mindspore import Parameter
from src.tools.criterion import get_criterion, NetWithLoss
from src.args import args
from src.tools.cell import cast_amp
from src.tools.get_misc import get_model

param = {
    'patch_embed.proj.weight': 'patch_embed.proj.weight',
    'patch_embed.proj.bias': 'patch_embed.proj.bias',
    'patch_embed.norm.weight': 'patch_embed.norm.gamma',
    'patch_embed.norm.bias': 'patch_embed.norm.beta',
    'layers.0.blocks.0.norm1.weight': '0.blocks.0.norm1.gamma',
    'layers.0.blocks.0.norm1.bias': '0.blocks.0.norm1.beta',
    'layers.0.blocks.0.attn.relative_position_bias_table': '0.blocks.0.attn.relative_bias.relative_position_bias_table',
    'layers.0.blocks.0.attn.relative_position_index': '0.blocks.0.attn.relative_bias.relative_position_index',
    'layers.0.blocks.0.attn.qkv.weight': '0.blocks.0.attn.qkv.weight',
    'layers.0.blocks.0.attn.qkv.bias': '0.blocks.0.attn.qkv.bias',
    'layers.0.blocks.0.attn.proj.weight': '0.blocks.0.attn.proj.weight',
    'layers.0.blocks.0.attn.proj.bias': '0.blocks.0.attn.proj.bias',
    'layers.0.blocks.0.norm2.weight': '0.blocks.0.norm2.gamma',
    'layers.0.blocks.0.norm2.bias': '0.blocks.0.norm2.beta',
    'layers.0.blocks.0.mlp.fc1.weight': '0.blocks.0.mlp.fc1.weight',
    'layers.0.blocks.0.mlp.fc1.bias': '0.blocks.0.mlp.fc1.bias',
    'layers.0.blocks.0.mlp.fc2.weight': '0.blocks.0.mlp.fc2.weight',
    'layers.0.blocks.0.mlp.fc2.bias': '0.blocks.0.mlp.fc2.bias',
    'layers.0.blocks.1.attn_mask': '0.blocks.1.attn_mask',
    'layers.0.blocks.1.norm1.weight': '0.blocks.1.norm1.gamma',
    'layers.0.blocks.1.norm1.bias': '0.blocks.1.norm1.beta',
    'layers.0.blocks.1.attn.relative_position_bias_table': '0.blocks.1.attn.relative_bias.relative_position_bias_table',
    'layers.0.blocks.1.attn.relative_position_index': '0.blocks.1.attn.relative_bias.relative_position_index',
    'layers.0.blocks.1.attn.qkv.weight': '0.blocks.1.attn.qkv.weight',
    'layers.0.blocks.1.attn.qkv.bias': '0.blocks.1.attn.qkv.bias',
    'layers.0.blocks.1.attn.proj.weight': '0.blocks.1.attn.proj.weight',
    'layers.0.blocks.1.attn.proj.bias': '0.blocks.1.attn.proj.bias',
    'layers.0.blocks.1.norm2.weight': '0.blocks.1.norm2.gamma',
    'layers.0.blocks.1.norm2.bias': '0.blocks.1.norm2.beta',
    'layers.0.blocks.1.mlp.fc1.weight': '0.blocks.1.mlp.fc1.weight',
    'layers.0.blocks.1.mlp.fc1.bias': '0.blocks.1.mlp.fc1.bias',
    'layers.0.blocks.1.mlp.fc2.weight': '0.blocks.1.mlp.fc2.weight',
    'layers.0.blocks.1.mlp.fc2.bias': '0.blocks.1.mlp.fc2.bias',
    'layers.0.downsample.reduction.weight': '0.downsample.reduction.weight',
    'layers.0.downsample.norm.weight': '0.downsample.norm.gamma',
    'layers.0.downsample.norm.bias': '0.downsample.norm.beta',
    'layers.1.blocks.0.norm1.weight': '0.blocks.1.blocks.0.norm1.gamma',
    'layers.1.blocks.0.norm1.bias': '0.blocks.1.blocks.0.norm1.beta',
    'layers.1.blocks.0.attn.relative_position_bias_table': '0.blocks.1.blocks.0.attn.relative_bias.relative_position_bias_table',
    'layers.1.blocks.0.attn.relative_position_index': '0.blocks.1.blocks.0.attn.relative_bias.relative_position_index',
    'layers.1.blocks.0.attn.qkv.weight': '0.blocks.1.blocks.0.attn.qkv.weight',
    'layers.1.blocks.0.attn.qkv.bias': '0.blocks.1.blocks.0.attn.qkv.bias',
    'layers.1.blocks.0.attn.proj.weight': '0.blocks.1.blocks.0.attn.proj.weight',
    'layers.1.blocks.0.attn.proj.bias': '0.blocks.1.blocks.0.attn.proj.bias',
    'layers.1.blocks.0.norm2.weight': '0.blocks.1.blocks.0.norm2.gamma',
    'layers.1.blocks.0.norm2.bias': '0.blocks.1.blocks.0.norm2.beta',
    'layers.1.blocks.0.mlp.fc1.weight': '0.blocks.1.blocks.0.mlp.fc1.weight',
    'layers.1.blocks.0.mlp.fc1.bias': '0.blocks.1.blocks.0.mlp.fc1.bias',
    'layers.1.blocks.0.mlp.fc2.weight': '0.blocks.1.blocks.0.mlp.fc2.weight',
    'layers.1.blocks.0.mlp.fc2.bias': '0.blocks.1.blocks.0.mlp.fc2.bias',
    'layers.1.blocks.1.attn_mask': '0.blocks.1.blocks.1.attn_mask',
    'layers.1.blocks.1.norm1.weight': '0.blocks.1.blocks.1.norm1.gamma',
    'layers.1.blocks.1.norm1.bias': '0.blocks.1.blocks.1.norm1.beta',
    'layers.1.blocks.1.attn.relative_position_bias_table': '0.blocks.1.blocks.1.attn.relative_bias.relative_position_bias_table',
    'layers.1.blocks.1.attn.relative_position_index': '0.blocks.1.blocks.1.attn.relative_bias.relative_position_index',
    'layers.1.blocks.1.attn.qkv.weight': '0.blocks.1.blocks.1.attn.qkv.weight',
    'layers.1.blocks.1.attn.qkv.bias': '0.blocks.1.blocks.1.attn.qkv.bias',
    'layers.1.blocks.1.attn.proj.weight': '0.blocks.1.blocks.1.attn.proj.weight',
    'layers.1.blocks.1.attn.proj.bias': '0.blocks.1.blocks.1.attn.proj.bias',
    'layers.1.blocks.1.norm2.weight': '0.blocks.1.blocks.1.norm2.gamma',
    'layers.1.blocks.1.norm2.bias': '0.blocks.1.blocks.1.norm2.beta',
    'layers.1.blocks.1.mlp.fc1.weight': '0.blocks.1.blocks.1.mlp.fc1.weight',
    'layers.1.blocks.1.mlp.fc1.bias': '0.blocks.1.blocks.1.mlp.fc1.bias',
    'layers.1.blocks.1.mlp.fc2.weight': '0.blocks.1.blocks.1.mlp.fc2.weight',
    'layers.1.blocks.1.mlp.fc2.bias': '0.blocks.1.blocks.1.mlp.fc2.bias',
    'layers.1.downsample.reduction.weight': '0.blocks.1.downsample.reduction.weight',
    'layers.1.downsample.norm.weight': '0.blocks.1.downsample.norm.gamma',
    'layers.1.downsample.norm.bias': '0.blocks.1.downsample.norm.beta',
    'layers.2.blocks.0.norm1.weight': '0.blocks.2.blocks.0.norm1.gamma',
    'layers.2.blocks.0.norm1.bias': '0.blocks.2.blocks.0.norm1.beta',
    'layers.2.blocks.0.attn.relative_position_bias_table': '0.blocks.2.blocks.0.attn.relative_bias.relative_position_bias_table',
    'layers.2.blocks.0.attn.relative_position_index': '0.blocks.2.blocks.0.attn.relative_bias.relative_position_index',
    'layers.2.blocks.0.attn.qkv.weight': '0.blocks.2.blocks.0.attn.qkv.weight',
    'layers.2.blocks.0.attn.qkv.bias': '0.blocks.2.blocks.0.attn.qkv.bias',
    'layers.2.blocks.0.attn.proj.weight': '0.blocks.2.blocks.0.attn.proj.weight',
    'layers.2.blocks.0.attn.proj.bias': '0.blocks.2.blocks.0.attn.proj.bias',
    'layers.2.blocks.0.norm2.weight': '0.blocks.2.blocks.0.norm2.gamma',
    'layers.2.blocks.0.norm2.bias': '0.blocks.2.blocks.0.norm2.beta',
    'layers.2.blocks.0.mlp.fc1.weight': '0.blocks.2.blocks.0.mlp.fc1.weight',
    'layers.2.blocks.0.mlp.fc1.bias': '0.blocks.2.blocks.0.mlp.fc1.bias',
    'layers.2.blocks.0.mlp.fc2.weight': '0.blocks.2.blocks.0.mlp.fc2.weight',
    'layers.2.blocks.0.mlp.fc2.bias': '0.blocks.2.blocks.0.mlp.fc2.bias',
    'layers.2.blocks.1.attn_mask': '0.blocks.2.blocks.1.attn_mask',
    'layers.2.blocks.1.norm1.weight': '0.blocks.2.blocks.1.norm1.gamma',
    'layers.2.blocks.1.norm1.bias': '0.blocks.2.blocks.1.norm1.beta',
    'layers.2.blocks.1.attn.relative_position_bias_table': '0.blocks.2.blocks.1.attn.relative_bias.relative_position_bias_table',
    'layers.2.blocks.1.attn.relative_position_index': '0.blocks.2.blocks.1.attn.relative_bias.relative_position_index',
    'layers.2.blocks.1.attn.qkv.weight': '0.blocks.2.blocks.1.attn.qkv.weight',
    'layers.2.blocks.1.attn.qkv.bias': '0.blocks.2.blocks.1.attn.qkv.bias',
    'layers.2.blocks.1.attn.proj.weight': '0.blocks.2.blocks.1.attn.proj.weight',
    'layers.2.blocks.1.attn.proj.bias': '0.blocks.2.blocks.1.attn.proj.bias',
    'layers.2.blocks.1.norm2.weight': '0.blocks.2.blocks.1.norm2.gamma',
    'layers.2.blocks.1.norm2.bias': '0.blocks.2.blocks.1.norm2.beta',
    'layers.2.blocks.1.mlp.fc1.weight': '0.blocks.2.blocks.1.mlp.fc1.weight',
    'layers.2.blocks.1.mlp.fc1.bias': '0.blocks.2.blocks.1.mlp.fc1.bias',
    'layers.2.blocks.1.mlp.fc2.weight': '0.blocks.2.blocks.1.mlp.fc2.weight',
    'layers.2.blocks.1.mlp.fc2.bias': '0.blocks.2.blocks.1.mlp.fc2.bias',
    'layers.2.blocks.2.norm1.weight': '0.blocks.2.blocks.2.norm1.gamma',
    'layers.2.blocks.2.norm1.bias': '0.blocks.2.blocks.2.norm1.beta',
    'layers.2.blocks.2.attn.relative_position_bias_table': '0.blocks.2.blocks.2.attn.relative_bias.relative_position_bias_table',
    'layers.2.blocks.2.attn.relative_position_index': '0.blocks.2.blocks.2.attn.relative_bias.relative_position_index',
    'layers.2.blocks.2.attn.qkv.weight': '0.blocks.2.blocks.2.attn.qkv.weight',
    'layers.2.blocks.2.attn.qkv.bias': '0.blocks.2.blocks.2.attn.qkv.bias',
    'layers.2.blocks.2.attn.proj.weight': '0.blocks.2.blocks.2.attn.proj.weight',
    'layers.2.blocks.2.attn.proj.bias': '0.blocks.2.blocks.2.attn.proj.bias',
    'layers.2.blocks.2.norm2.weight': '0.blocks.2.blocks.2.norm2.gamma',
    'layers.2.blocks.2.norm2.bias': '0.blocks.2.blocks.2.norm2.beta',
    'layers.2.blocks.2.mlp.fc1.weight': '0.blocks.2.blocks.2.mlp.fc1.weight',
    'layers.2.blocks.2.mlp.fc1.bias': '0.blocks.2.blocks.2.mlp.fc1.bias',
    'layers.2.blocks.2.mlp.fc2.weight': '0.blocks.2.blocks.2.mlp.fc2.weight',
    'layers.2.blocks.2.mlp.fc2.bias': '0.blocks.2.blocks.2.mlp.fc2.bias',
    'layers.2.blocks.3.attn_mask': '0.blocks.2.blocks.3.attn_mask',
    'layers.2.blocks.3.norm1.weight': '0.blocks.2.blocks.3.norm1.gamma',
    'layers.2.blocks.3.norm1.bias': '0.blocks.2.blocks.3.norm1.beta',
    'layers.2.blocks.3.attn.relative_position_bias_table': '0.blocks.2.blocks.3.attn.relative_bias.relative_position_bias_table',
    'layers.2.blocks.3.attn.relative_position_index': '0.blocks.2.blocks.3.attn.relative_bias.relative_position_index',
    'layers.2.blocks.3.attn.qkv.weight': '0.blocks.2.blocks.3.attn.qkv.weight',
    'layers.2.blocks.3.attn.qkv.bias': '0.blocks.2.blocks.3.attn.qkv.bias',
    'layers.2.blocks.3.attn.proj.weight': '0.blocks.2.blocks.3.attn.proj.weight',
    'layers.2.blocks.3.attn.proj.bias': '0.blocks.2.blocks.3.attn.proj.bias',
    'layers.2.blocks.3.norm2.weight': '0.blocks.2.blocks.3.norm2.gamma',
    'layers.2.blocks.3.norm2.bias': '0.blocks.2.blocks.3.norm2.beta',
    'layers.2.blocks.3.mlp.fc1.weight': '0.blocks.2.blocks.3.mlp.fc1.weight',
    'layers.2.blocks.3.mlp.fc1.bias': '0.blocks.2.blocks.3.mlp.fc1.bias',
    'layers.2.blocks.3.mlp.fc2.weight': '0.blocks.2.blocks.3.mlp.fc2.weight',
    'layers.2.blocks.3.mlp.fc2.bias': '0.blocks.2.blocks.3.mlp.fc2.bias',
    'layers.2.blocks.4.norm1.weight': '0.blocks.2.blocks.4.norm1.gamma',
    'layers.2.blocks.4.norm1.bias': '0.blocks.2.blocks.4.norm1.beta',
    'layers.2.blocks.4.attn.relative_position_bias_table': '0.blocks.2.blocks.4.attn.relative_bias.relative_position_bias_table',
    'layers.2.blocks.4.attn.relative_position_index': '0.blocks.2.blocks.4.attn.relative_bias.relative_position_index',
    'layers.2.blocks.4.attn.qkv.weight': '0.blocks.2.blocks.4.attn.qkv.weight',
    'layers.2.blocks.4.attn.qkv.bias': '0.blocks.2.blocks.4.attn.qkv.bias',
    'layers.2.blocks.4.attn.proj.weight': '0.blocks.2.blocks.4.attn.proj.weight',
    'layers.2.blocks.4.attn.proj.bias': '0.blocks.2.blocks.4.attn.proj.bias',
    'layers.2.blocks.4.norm2.weight': '0.blocks.2.blocks.4.norm2.gamma',
    'layers.2.blocks.4.norm2.bias': '0.blocks.2.blocks.4.norm2.beta',
    'layers.2.blocks.4.mlp.fc1.weight': '0.blocks.2.blocks.4.mlp.fc1.weight',
    'layers.2.blocks.4.mlp.fc1.bias': '0.blocks.2.blocks.4.mlp.fc1.bias',
    'layers.2.blocks.4.mlp.fc2.weight': '0.blocks.2.blocks.4.mlp.fc2.weight',
    'layers.2.blocks.4.mlp.fc2.bias': '0.blocks.2.blocks.4.mlp.fc2.bias',
    'layers.2.blocks.5.attn_mask': '0.blocks.2.blocks.5.attn_mask',
    'layers.2.blocks.5.norm1.weight': '0.blocks.2.blocks.5.norm1.gamma',
    'layers.2.blocks.5.norm1.bias': '0.blocks.2.blocks.5.norm1.beta',
    'layers.2.blocks.5.attn.relative_position_bias_table': '0.blocks.2.blocks.5.attn.relative_bias.relative_position_bias_table',
    'layers.2.blocks.5.attn.relative_position_index': '0.blocks.2.blocks.5.attn.relative_bias.relative_position_index',
    'layers.2.blocks.5.attn.qkv.weight': '0.blocks.2.blocks.5.attn.qkv.weight',
    'layers.2.blocks.5.attn.qkv.bias': '0.blocks.2.blocks.5.attn.qkv.bias',
    'layers.2.blocks.5.attn.proj.weight': '0.blocks.2.blocks.5.attn.proj.weight',
    'layers.2.blocks.5.attn.proj.bias': '0.blocks.2.blocks.5.attn.proj.bias',
    'layers.2.blocks.5.norm2.weight': '0.blocks.2.blocks.5.norm2.gamma',
    'layers.2.blocks.5.norm2.bias': '0.blocks.2.blocks.5.norm2.beta',
    'layers.2.blocks.5.mlp.fc1.weight': '0.blocks.2.blocks.5.mlp.fc1.weight',
    'layers.2.blocks.5.mlp.fc1.bias': '0.blocks.2.blocks.5.mlp.fc1.bias',
    'layers.2.blocks.5.mlp.fc2.weight': '0.blocks.2.blocks.5.mlp.fc2.weight',
    'layers.2.blocks.5.mlp.fc2.bias': '0.blocks.2.blocks.5.mlp.fc2.bias',
    'layers.2.blocks.6.norm1.weight': '0.blocks.2.blocks.6.norm1.gamma',
    'layers.2.blocks.6.norm1.bias': '0.blocks.2.blocks.6.norm1.beta',
    'layers.2.blocks.6.attn.relative_position_bias_table': '0.blocks.2.blocks.6.attn.relative_bias.relative_position_bias_table',
    'layers.2.blocks.6.attn.relative_position_index': '0.blocks.2.blocks.6.attn.relative_bias.relative_position_index',
    'layers.2.blocks.6.attn.qkv.weight': '0.blocks.2.blocks.6.attn.qkv.weight',
    'layers.2.blocks.6.attn.qkv.bias': '0.blocks.2.blocks.6.attn.qkv.bias',
    'layers.2.blocks.6.attn.proj.weight': '0.blocks.2.blocks.6.attn.proj.weight',
    'layers.2.blocks.6.attn.proj.bias': '0.blocks.2.blocks.6.attn.proj.bias',
    'layers.2.blocks.6.norm2.weight': '0.blocks.2.blocks.6.norm2.gamma',
    'layers.2.blocks.6.norm2.bias': '0.blocks.2.blocks.6.norm2.beta',
    'layers.2.blocks.6.mlp.fc1.weight': '0.blocks.2.blocks.6.mlp.fc1.weight',
    'layers.2.blocks.6.mlp.fc1.bias': '0.blocks.2.blocks.6.mlp.fc1.bias',
    'layers.2.blocks.6.mlp.fc2.weight': '0.blocks.2.blocks.6.mlp.fc2.weight',
    'layers.2.blocks.6.mlp.fc2.bias': '0.blocks.2.blocks.6.mlp.fc2.bias',
    'layers.2.blocks.7.attn_mask': '0.blocks.2.blocks.7.attn_mask',
    'layers.2.blocks.7.norm1.weight': '0.blocks.2.blocks.7.norm1.gamma',
    'layers.2.blocks.7.norm1.bias': '0.blocks.2.blocks.7.norm1.beta',
    'layers.2.blocks.7.attn.relative_position_bias_table': '0.blocks.2.blocks.7.attn.relative_bias.relative_position_bias_table',
    'layers.2.blocks.7.attn.relative_position_index': '0.blocks.2.blocks.7.attn.relative_bias.relative_position_index',
    'layers.2.blocks.7.attn.qkv.weight': '0.blocks.2.blocks.7.attn.qkv.weight',
    'layers.2.blocks.7.attn.qkv.bias': '0.blocks.2.blocks.7.attn.qkv.bias',
    'layers.2.blocks.7.attn.proj.weight': '0.blocks.2.blocks.7.attn.proj.weight',
    'layers.2.blocks.7.attn.proj.bias': '0.blocks.2.blocks.7.attn.proj.bias',
    'layers.2.blocks.7.norm2.weight': '0.blocks.2.blocks.7.norm2.gamma',
    'layers.2.blocks.7.norm2.bias': '0.blocks.2.blocks.7.norm2.beta',
    'layers.2.blocks.7.mlp.fc1.weight': '0.blocks.2.blocks.7.mlp.fc1.weight',
    'layers.2.blocks.7.mlp.fc1.bias': '0.blocks.2.blocks.7.mlp.fc1.bias',
    'layers.2.blocks.7.mlp.fc2.weight': '0.blocks.2.blocks.7.mlp.fc2.weight',
    'layers.2.blocks.7.mlp.fc2.bias': '0.blocks.2.blocks.7.mlp.fc2.bias',
    'layers.2.blocks.8.norm1.weight': '0.blocks.2.blocks.8.norm1.gamma',
    'layers.2.blocks.8.norm1.bias': '0.blocks.2.blocks.8.norm1.beta',
    'layers.2.blocks.8.attn.relative_position_bias_table': '0.blocks.2.blocks.8.attn.relative_bias.relative_position_bias_table',
    'layers.2.blocks.8.attn.relative_position_index': '0.blocks.2.blocks.8.attn.relative_bias.relative_position_index',
    'layers.2.blocks.8.attn.qkv.weight': '0.blocks.2.blocks.8.attn.qkv.weight',
    'layers.2.blocks.8.attn.qkv.bias': '0.blocks.2.blocks.8.attn.qkv.bias',
    'layers.2.blocks.8.attn.proj.weight': '0.blocks.2.blocks.8.attn.proj.weight',
    'layers.2.blocks.8.attn.proj.bias': '0.blocks.2.blocks.8.attn.proj.bias',
    'layers.2.blocks.8.norm2.weight': '0.blocks.2.blocks.8.norm2.gamma',
    'layers.2.blocks.8.norm2.bias': '0.blocks.2.blocks.8.norm2.beta',
    'layers.2.blocks.8.mlp.fc1.weight': '0.blocks.2.blocks.8.mlp.fc1.weight',
    'layers.2.blocks.8.mlp.fc1.bias': '0.blocks.2.blocks.8.mlp.fc1.bias',
    'layers.2.blocks.8.mlp.fc2.weight': '0.blocks.2.blocks.8.mlp.fc2.weight',
    'layers.2.blocks.8.mlp.fc2.bias': '0.blocks.2.blocks.8.mlp.fc2.bias',
    'layers.2.blocks.9.attn_mask': '0.blocks.2.blocks.9.attn_mask',
    'layers.2.blocks.9.norm1.weight': '0.blocks.2.blocks.9.norm1.gamma',
    'layers.2.blocks.9.norm1.bias': '0.blocks.2.blocks.9.norm1.beta',
    'layers.2.blocks.9.attn.relative_position_bias_table': '0.blocks.2.blocks.9.attn.relative_bias.relative_position_bias_table',
    'layers.2.blocks.9.attn.relative_position_index': '0.blocks.2.blocks.9.attn.relative_bias.relative_position_index',
    'layers.2.blocks.9.attn.qkv.weight': '0.blocks.2.blocks.9.attn.qkv.weight',
    'layers.2.blocks.9.attn.qkv.bias': '0.blocks.2.blocks.9.attn.qkv.bias',
    'layers.2.blocks.9.attn.proj.weight': '0.blocks.2.blocks.9.attn.proj.weight',
    'layers.2.blocks.9.attn.proj.bias': '0.blocks.2.blocks.9.attn.proj.bias',
    'layers.2.blocks.9.norm2.weight': '0.blocks.2.blocks.9.norm2.gamma',
    'layers.2.blocks.9.norm2.bias': '0.blocks.2.blocks.9.norm2.beta',
    'layers.2.blocks.9.mlp.fc1.weight': '0.blocks.2.blocks.9.mlp.fc1.weight',
    'layers.2.blocks.9.mlp.fc1.bias': '0.blocks.2.blocks.9.mlp.fc1.bias',
    'layers.2.blocks.9.mlp.fc2.weight': '0.blocks.2.blocks.9.mlp.fc2.weight',
    'layers.2.blocks.9.mlp.fc2.bias': '0.blocks.2.blocks.9.mlp.fc2.bias',
    'layers.2.blocks.10.norm1.weight': '0.blocks.2.blocks.10.norm1.gamma',
    'layers.2.blocks.10.norm1.bias': '0.blocks.2.blocks.10.norm1.beta',
    'layers.2.blocks.10.attn.relative_position_bias_table': '0.blocks.2.blocks.10.attn.relative_bias.relative_position_bias_table',
    'layers.2.blocks.10.attn.relative_position_index': '0.blocks.2.blocks.10.attn.relative_bias.relative_position_index',
    'layers.2.blocks.10.attn.qkv.weight': '0.blocks.2.blocks.10.attn.qkv.weight',
    'layers.2.blocks.10.attn.qkv.bias': '0.blocks.2.blocks.10.attn.qkv.bias',
    'layers.2.blocks.10.attn.proj.weight': '0.blocks.2.blocks.10.attn.proj.weight',
    'layers.2.blocks.10.attn.proj.bias': '0.blocks.2.blocks.10.attn.proj.bias',
    'layers.2.blocks.10.norm2.weight': '0.blocks.2.blocks.10.norm2.gamma',
    'layers.2.blocks.10.norm2.bias': '0.blocks.2.blocks.10.norm2.beta',
    'layers.2.blocks.10.mlp.fc1.weight': '0.blocks.2.blocks.10.mlp.fc1.weight',
    'layers.2.blocks.10.mlp.fc1.bias': '0.blocks.2.blocks.10.mlp.fc1.bias',
    'layers.2.blocks.10.mlp.fc2.weight': '0.blocks.2.blocks.10.mlp.fc2.weight',
    'layers.2.blocks.10.mlp.fc2.bias': '0.blocks.2.blocks.10.mlp.fc2.bias',
    'layers.2.blocks.11.attn_mask': '0.blocks.2.blocks.11.attn_mask',
    'layers.2.blocks.11.norm1.weight': '0.blocks.2.blocks.11.norm1.gamma',
    'layers.2.blocks.11.norm1.bias': '0.blocks.2.blocks.11.norm1.beta',
    'layers.2.blocks.11.attn.relative_position_bias_table': '0.blocks.2.blocks.11.attn.relative_bias.relative_position_bias_table',
    'layers.2.blocks.11.attn.relative_position_index': '0.blocks.2.blocks.11.attn.relative_bias.relative_position_index',
    'layers.2.blocks.11.attn.qkv.weight': '0.blocks.2.blocks.11.attn.qkv.weight',
    'layers.2.blocks.11.attn.qkv.bias': '0.blocks.2.blocks.11.attn.qkv.bias',
    'layers.2.blocks.11.attn.proj.weight': '0.blocks.2.blocks.11.attn.proj.weight',
    'layers.2.blocks.11.attn.proj.bias': '0.blocks.2.blocks.11.attn.proj.bias',
    'layers.2.blocks.11.norm2.weight': '0.blocks.2.blocks.11.norm2.gamma',
    'layers.2.blocks.11.norm2.bias': '0.blocks.2.blocks.11.norm2.beta',
    'layers.2.blocks.11.mlp.fc1.weight': '0.blocks.2.blocks.11.mlp.fc1.weight',
    'layers.2.blocks.11.mlp.fc1.bias': '0.blocks.2.blocks.11.mlp.fc1.bias',
    'layers.2.blocks.11.mlp.fc2.weight': '0.blocks.2.blocks.11.mlp.fc2.weight',
    'layers.2.blocks.11.mlp.fc2.bias': '0.blocks.2.blocks.11.mlp.fc2.bias',
    'layers.2.blocks.12.norm1.weight': '0.blocks.2.blocks.12.norm1.gamma',
    'layers.2.blocks.12.norm1.bias': '0.blocks.2.blocks.12.norm1.beta',
    'layers.2.blocks.12.attn.relative_position_bias_table': '0.blocks.2.blocks.12.attn.relative_bias.relative_position_bias_table',
    'layers.2.blocks.12.attn.relative_position_index': '0.blocks.2.blocks.12.attn.relative_bias.relative_position_index',
    'layers.2.blocks.12.attn.qkv.weight': '0.blocks.2.blocks.12.attn.qkv.weight',
    'layers.2.blocks.12.attn.qkv.bias': '0.blocks.2.blocks.12.attn.qkv.bias',
    'layers.2.blocks.12.attn.proj.weight': '0.blocks.2.blocks.12.attn.proj.weight',
    'layers.2.blocks.12.attn.proj.bias': '0.blocks.2.blocks.12.attn.proj.bias',
    'layers.2.blocks.12.norm2.weight': '0.blocks.2.blocks.12.norm2.gamma',
    'layers.2.blocks.12.norm2.bias': '0.blocks.2.blocks.12.norm2.beta',
    'layers.2.blocks.12.mlp.fc1.weight': '0.blocks.2.blocks.12.mlp.fc1.weight',
    'layers.2.blocks.12.mlp.fc1.bias': '0.blocks.2.blocks.12.mlp.fc1.bias',
    'layers.2.blocks.12.mlp.fc2.weight': '0.blocks.2.blocks.12.mlp.fc2.weight',
    'layers.2.blocks.12.mlp.fc2.bias': '0.blocks.2.blocks.12.mlp.fc2.bias',
    'layers.2.blocks.13.attn_mask': '0.blocks.2.blocks.13.attn_mask',
    'layers.2.blocks.13.norm1.weight': '0.blocks.2.blocks.13.norm1.gamma',
    'layers.2.blocks.13.norm1.bias': '0.blocks.2.blocks.13.norm1.beta',
    'layers.2.blocks.13.attn.relative_position_bias_table': '0.blocks.2.blocks.13.attn.relative_bias.relative_position_bias_table',
    'layers.2.blocks.13.attn.relative_position_index': '0.blocks.2.blocks.13.attn.relative_bias.relative_position_index',
    'layers.2.blocks.13.attn.qkv.weight': '0.blocks.2.blocks.13.attn.qkv.weight',
    'layers.2.blocks.13.attn.qkv.bias': '0.blocks.2.blocks.13.attn.qkv.bias',
    'layers.2.blocks.13.attn.proj.weight': '0.blocks.2.blocks.13.attn.proj.weight',
    'layers.2.blocks.13.attn.proj.bias': '0.blocks.2.blocks.13.attn.proj.bias',
    'layers.2.blocks.13.norm2.weight': '0.blocks.2.blocks.13.norm2.gamma',
    'layers.2.blocks.13.norm2.bias': '0.blocks.2.blocks.13.norm2.beta',
    'layers.2.blocks.13.mlp.fc1.weight': '0.blocks.2.blocks.13.mlp.fc1.weight',
    'layers.2.blocks.13.mlp.fc1.bias': '0.blocks.2.blocks.13.mlp.fc1.bias',
    'layers.2.blocks.13.mlp.fc2.weight': '0.blocks.2.blocks.13.mlp.fc2.weight',
    'layers.2.blocks.13.mlp.fc2.bias': '0.blocks.2.blocks.13.mlp.fc2.bias',
    'layers.2.blocks.14.norm1.weight': '0.blocks.2.blocks.14.norm1.gamma',
    'layers.2.blocks.14.norm1.bias': '0.blocks.2.blocks.14.norm1.beta',
    'layers.2.blocks.14.attn.relative_position_bias_table': '0.blocks.2.blocks.14.attn.relative_bias.relative_position_bias_table',
    'layers.2.blocks.14.attn.relative_position_index': '0.blocks.2.blocks.14.attn.relative_bias.relative_position_index',
    'layers.2.blocks.14.attn.qkv.weight': '0.blocks.2.blocks.14.attn.qkv.weight',
    'layers.2.blocks.14.attn.qkv.bias': '0.blocks.2.blocks.14.attn.qkv.bias',
    'layers.2.blocks.14.attn.proj.weight': '0.blocks.2.blocks.14.attn.proj.weight',
    'layers.2.blocks.14.attn.proj.bias': '0.blocks.2.blocks.14.attn.proj.bias',
    'layers.2.blocks.14.norm2.weight': '0.blocks.2.blocks.14.norm2.gamma',
    'layers.2.blocks.14.norm2.bias': '0.blocks.2.blocks.14.norm2.beta',
    'layers.2.blocks.14.mlp.fc1.weight': '0.blocks.2.blocks.14.mlp.fc1.weight',
    'layers.2.blocks.14.mlp.fc1.bias': '0.blocks.2.blocks.14.mlp.fc1.bias',
    'layers.2.blocks.14.mlp.fc2.weight': '0.blocks.2.blocks.14.mlp.fc2.weight',
    'layers.2.blocks.14.mlp.fc2.bias': '0.blocks.2.blocks.14.mlp.fc2.bias',
    'layers.2.blocks.15.attn_mask': '0.blocks.2.blocks.15.attn_mask',
    'layers.2.blocks.15.norm1.weight': '0.blocks.2.blocks.15.norm1.gamma',
    'layers.2.blocks.15.norm1.bias': '0.blocks.2.blocks.15.norm1.beta',
    'layers.2.blocks.15.attn.relative_position_bias_table': '0.blocks.2.blocks.15.attn.relative_bias.relative_position_bias_table',
    'layers.2.blocks.15.attn.relative_position_index': '0.blocks.2.blocks.15.attn.relative_bias.relative_position_index',
    'layers.2.blocks.15.attn.qkv.weight': '0.blocks.2.blocks.15.attn.qkv.weight',
    'layers.2.blocks.15.attn.qkv.bias': '0.blocks.2.blocks.15.attn.qkv.bias',
    'layers.2.blocks.15.attn.proj.weight': '0.blocks.2.blocks.15.attn.proj.weight',
    'layers.2.blocks.15.attn.proj.bias': '0.blocks.2.blocks.15.attn.proj.bias',
    'layers.2.blocks.15.norm2.weight': '0.blocks.2.blocks.15.norm2.gamma',
    'layers.2.blocks.15.norm2.bias': '0.blocks.2.blocks.15.norm2.beta',
    'layers.2.blocks.15.mlp.fc1.weight': '0.blocks.2.blocks.15.mlp.fc1.weight',
    'layers.2.blocks.15.mlp.fc1.bias': '0.blocks.2.blocks.15.mlp.fc1.bias',
    'layers.2.blocks.15.mlp.fc2.weight': '0.blocks.2.blocks.15.mlp.fc2.weight',
    'layers.2.blocks.15.mlp.fc2.bias': '0.blocks.2.blocks.15.mlp.fc2.bias',
    'layers.2.blocks.16.norm1.weight': '0.blocks.2.blocks.16.norm1.gamma',
    'layers.2.blocks.16.norm1.bias': '0.blocks.2.blocks.16.norm1.beta',
    'layers.2.blocks.16.attn.relative_position_bias_table': '0.blocks.2.blocks.16.attn.relative_bias.relative_position_bias_table',
    'layers.2.blocks.16.attn.relative_position_index': '0.blocks.2.blocks.16.attn.relative_bias.relative_position_index',
    'layers.2.blocks.16.attn.qkv.weight': '0.blocks.2.blocks.16.attn.qkv.weight',
    'layers.2.blocks.16.attn.qkv.bias': '0.blocks.2.blocks.16.attn.qkv.bias',
    'layers.2.blocks.16.attn.proj.weight': '0.blocks.2.blocks.16.attn.proj.weight',
    'layers.2.blocks.16.attn.proj.bias': '0.blocks.2.blocks.16.attn.proj.bias',
    'layers.2.blocks.16.norm2.weight': '0.blocks.2.blocks.16.norm2.gamma',
    'layers.2.blocks.16.norm2.bias': '0.blocks.2.blocks.16.norm2.beta',
    'layers.2.blocks.16.mlp.fc1.weight': '0.blocks.2.blocks.16.mlp.fc1.weight',
    'layers.2.blocks.16.mlp.fc1.bias': '0.blocks.2.blocks.16.mlp.fc1.bias',
    'layers.2.blocks.16.mlp.fc2.weight': '0.blocks.2.blocks.16.mlp.fc2.weight',
    'layers.2.blocks.16.mlp.fc2.bias': '0.blocks.2.blocks.16.mlp.fc2.bias',
    'layers.2.blocks.17.attn_mask': '0.blocks.2.blocks.17.attn_mask',
    'layers.2.blocks.17.norm1.weight': '0.blocks.2.blocks.17.norm1.gamma',
    'layers.2.blocks.17.norm1.bias': '0.blocks.2.blocks.17.norm1.beta',
    'layers.2.blocks.17.attn.relative_position_bias_table': '0.blocks.2.blocks.17.attn.relative_bias.relative_position_bias_table',
    'layers.2.blocks.17.attn.relative_position_index': '0.blocks.2.blocks.17.attn.relative_bias.relative_position_index',
    'layers.2.blocks.17.attn.qkv.weight': '0.blocks.2.blocks.17.attn.qkv.weight',
    'layers.2.blocks.17.attn.qkv.bias': '0.blocks.2.blocks.17.attn.qkv.bias',
    'layers.2.blocks.17.attn.proj.weight': '0.blocks.2.blocks.17.attn.proj.weight',
    'layers.2.blocks.17.attn.proj.bias': '0.blocks.2.blocks.17.attn.proj.bias',
    'layers.2.blocks.17.norm2.weight': '0.blocks.2.blocks.17.norm2.gamma',
    'layers.2.blocks.17.norm2.bias': '0.blocks.2.blocks.17.norm2.beta',
    'layers.2.blocks.17.mlp.fc1.weight': '0.blocks.2.blocks.17.mlp.fc1.weight',
    'layers.2.blocks.17.mlp.fc1.bias': '0.blocks.2.blocks.17.mlp.fc1.bias',
    'layers.2.blocks.17.mlp.fc2.weight': '0.blocks.2.blocks.17.mlp.fc2.weight',
    'layers.2.blocks.17.mlp.fc2.bias': '0.blocks.2.blocks.17.mlp.fc2.bias',
    'layers.2.downsample.reduction.weight': '0.blocks.2.downsample.reduction.weight',
    'layers.2.downsample.norm.weight': '0.blocks.2.downsample.norm.gamma',
    'layers.2.downsample.norm.bias': '0.blocks.2.downsample.norm.beta',
    'layers.3.blocks.0.norm1.weight': '0.blocks.3.blocks.0.norm1.gamma',
    'layers.3.blocks.0.norm1.bias': '0.blocks.3.blocks.0.norm1.beta',
    'layers.3.blocks.0.attn.relative_position_bias_table': '0.blocks.3.blocks.0.attn.relative_bias.relative_position_bias_table',
    'layers.3.blocks.0.attn.relative_position_index': '0.blocks.3.blocks.0.attn.relative_bias.relative_position_index',
    'layers.3.blocks.0.attn.qkv.weight': '0.blocks.3.blocks.0.attn.qkv.weight',
    'layers.3.blocks.0.attn.qkv.bias': '0.blocks.3.blocks.0.attn.qkv.bias',
    'layers.3.blocks.0.attn.proj.weight': '0.blocks.3.blocks.0.attn.proj.weight',
    'layers.3.blocks.0.attn.proj.bias': '0.blocks.3.blocks.0.attn.proj.bias',
    'layers.3.blocks.0.norm2.weight': '0.blocks.3.blocks.0.norm2.gamma',
    'layers.3.blocks.0.norm2.bias': '0.blocks.3.blocks.0.norm2.beta',
    'layers.3.blocks.0.mlp.fc1.weight': '0.blocks.3.blocks.0.mlp.fc1.weight',
    'layers.3.blocks.0.mlp.fc1.bias': '0.blocks.3.blocks.0.mlp.fc1.bias',
    'layers.3.blocks.0.mlp.fc2.weight': '0.blocks.3.blocks.0.mlp.fc2.weight',
    'layers.3.blocks.0.mlp.fc2.bias': '0.blocks.3.blocks.0.mlp.fc2.bias',
    'layers.3.blocks.1.norm1.weight': '0.blocks.3.blocks.1.norm1.gamma',
    'layers.3.blocks.1.norm1.bias': '0.blocks.3.blocks.1.norm1.beta',
    'layers.3.blocks.1.attn.relative_position_bias_table': '0.blocks.3.blocks.1.attn.relative_bias.relative_position_bias_table',
    'layers.3.blocks.1.attn.relative_position_index': '0.blocks.3.blocks.1.attn.relative_bias.relative_position_index',
    'layers.3.blocks.1.attn.qkv.weight': '0.blocks.3.blocks.1.attn.qkv.weight',
    'layers.3.blocks.1.attn.qkv.bias': '0.blocks.3.blocks.1.attn.qkv.bias',
    'layers.3.blocks.1.attn.proj.weight': '0.blocks.3.blocks.1.attn.proj.weight',
    'layers.3.blocks.1.attn.proj.bias': '0.blocks.3.blocks.1.attn.proj.bias',
    'layers.3.blocks.1.norm2.weight': '0.blocks.3.blocks.1.norm2.gamma',
    'layers.3.blocks.1.norm2.bias': '0.blocks.3.blocks.1.norm2.beta',
    'layers.3.blocks.1.mlp.fc1.weight': '0.blocks.3.blocks.1.mlp.fc1.weight',
    'layers.3.blocks.1.mlp.fc1.bias': '0.blocks.3.blocks.1.mlp.fc1.bias',
    'layers.3.blocks.1.mlp.fc2.weight': '0.blocks.3.blocks.1.mlp.fc2.weight',
    'layers.3.blocks.1.mlp.fc2.bias': '0.blocks.3.blocks.1.mlp.fc2.bias',
    'norm.weight': 'norm.gamma',
    'norm.bias': 'norm.beta',
    'head.weight': 'head.weight',
    'head.bias': 'head.bias',

}

def getmindsporeparms():
    """ get torch params"""
    net = get_model(args)
    cast_amp(net)
    print("start get mindspore params.")
    for param in net.get_parameters():
        print(param.name)
        print(param.shape)


def gettorchparms():
    """ get torch params"""
    par_dict = torch.load('./swin_large_patch4_window7_224_22k.pth', map_location='cpu')
    print("start get torch params.")
    for name in par_dict:
        parameter = par_dict[name]
        for para in parameter:
            print(para)
            print(parameter[para].shape)


def pytorch2mindspore():
    """

    Returns:
        object:
    """
    par_dict = torch.load('./swin_large_patch4_window7_224_22k.pth', map_location='cpu')
    new_params_list = []
    for name in par_dict:
        print("name is:", name)
        parameter = par_dict[name]
        for torch_name in parameter:
            print("torch name is111:", torch_name)
            torch_param = parameter[torch_name]
            param_dict = {}
            ms_name = param[torch_name]
            print("ms_name is:", ms_name)
            param_dict['name'] = ms_name
            a = torch_param.numpy()
            if torch_name.endswith('attn_mask'):
                # torch shape is (6,49,49), reshape to (1,6,1,49,49)
                a = np.expand_dims(a, axis=0)
                a = np.expand_dims(a, axis=2)
                print("attn_mask:", torch_name, "shape is:", a.shape)
            if torch_name.endswith('relative_position_index'):
                # torch shape is (49,49), reshape to (2401)
                a = a.reshape(-1)
                print("relative_position_index", torch_name, "shape is:", a.shape)
            param_dict['data'] = Tensor(a)
            new_params_list.append(param_dict)

    save_checkpoint(new_params_list, 'swin_transformer_large_22k.ckpt')


if __name__ == "__main__":
    # gettorchparms()
    # getmindsporeparms()
    pytorch2mindspore()

