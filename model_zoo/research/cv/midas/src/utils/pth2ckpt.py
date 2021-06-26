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
"""pth2ckpt."""
from mindspore import Tensor
from mindspore.train.serialization import save_checkpoint
import torch
import numpy as np


def pytorch2mindspore():
    """pth to ckpt."""
    par_dict = torch.load('model-f6b98070.pt', map_location='cpu')
    new_params_list = []
    for name in par_dict:
        param_dict = {}
        parameter = par_dict[name]
        name = name.replace('pretrained.', 'backbone_', 1)
        name = name.replace('backbone_layer1.4.0.', 'backbone_layer1.0.', 1)
        name = name.replace('backbone_layer1.4.1.', 'backbone_layer1.1.', 1)
        name = name.replace('backbone_layer1.4.2.', 'backbone_layer1.2.', 1)
        temp = name
        if not name.startswith('scratch'):
            if name.endswith('conv2.weight'):
                x = parameter.numpy()
                y = np.split(x, 32)
                for i in range(32):
                    name = temp[:temp.rfind('weight')] + 'convs.' + str(i) + '.weight'
                    data = Tensor(y[i])
                    new_params_list.append({"name": name, 'data': data})
                continue
            if name.endswith('conv2.weight'):
                continue
        name = name.replace('scratch.layer1_rn', 'layer1_rn_scratch', 1)
        name = name.replace('scratch.layer2_rn', 'layer2_rn_scratch', 1)
        name = name.replace('scratch.layer3_rn', 'layer3_rn_scratch', 1)
        name = name.replace('scratch.layer4_rn', 'layer4_rn_scratch', 1)
        name = name.replace('scratch.refinenet4', 'refinenet4_scratch', 1)
        name = name.replace('scratch.refinenet3', 'refinenet3_scratch', 1)
        name = name.replace('scratch.refinenet2', 'refinenet2_scratch', 1)
        name = name.replace('scratch.refinenet1', 'refinenet1_scratch', 1)
        name = name.replace('scratch.output_conv', 'output_conv_scratch', 1)
        if name.startswith('bn1.bias'):
            name = 'backbone_bn.beta'
        if name.startswith('bn1.weight'):
            name = 'backbone_bn.gamma'
        if name.startswith('conv1.weight'):
            name = 'backbone_conv.weight'
        if name.endswith('layer1.0.weight'):
            name = 'backbone_conv.weight'
        if name.endswith('layer1.1.weight'):
            name = 'backbone_bn.gamma'
        if name.endswith('layer1.1.bias'):
            name = 'backbone_bn.beta'
        if name.endswith('layer0.bn1.running_mean'):
            name = 'model.bn.moving_mean'
        if name.endswith('layer0.bn1.running_var'):
            name = 'model.bn.moving_variance'
        if name.endswith('bn1.weight'):
            name = name[:name.rfind('weight')]
            name = name + 'gamma'
        if name.endswith('bn1.bias'):
            name = name[:name.rfind('bias')]
            name = name + 'beta'
        if name.endswith('bn2.weight'):
            name = name[:name.rfind('weight')]
            name = name + 'gamma'
        if name.endswith('bn2.bias'):
            name = name[:name.rfind('bias')]
            name = name + 'beta'
        if name.endswith('bn3.weight'):
            name = name[:name.rfind('weight')]
            name = name + 'gamma'
        if name.endswith('bn3.bias'):
            name = name[:name.rfind('bias')]
            name = name + 'beta'
        if name.find('downsample') != -1:
            if name.endswith('0.weight'):
                name = name[:name.rfind('downsample')] + 'down_sample.conv.weight'
            if name.endswith('1.weight'):
                name = name[:name.rfind('downsample')] + 'down_sample.bn.gamma'
            if name.endswith('1.bias'):
                name = name[:name.rfind('downsample')] + 'down_sample.bn.beta'
            if name.endswith('1.running_mean'):
                name = name[:name.rfind('downsample')] + 'down_sample.bn.moving_mean'
            if name.endswith('1.running_var'):
                name = name[:name.rfind('downsample')] + 'down_sample.bn.moving_variance'

        if name.startswith('layer'):
            if name.endswith('conv1.weight'):
                name = name
            if name.endswith('bn1.weight'):
                name = name[:name.rfind('weight')] + 'gamma'
            if name.endswith('bn1.bias'):
                name = name[:name.rfind('bias')] + 'beta'
            if name.endswith('bn1.running_mean'):
                name = name[:name.rfind('running_mean')] + 'moving_mean'
            if name.endswith('bn1.running_var'):
                name = name[:name.rfind('running_var')] + 'moving_variance'
            if name.endswith('bn2.weight'):
                name = name[:name.rfind('weight')] + 'gamma'
            if name.endswith('bn2.bias'):
                name = name[:name.rfind('bias')] + 'beta'
            if name.endswith('bn2.running_mean'):
                name = name[:name.rfind('running_mean')] + 'moving_mean'
            if name.endswith('bn2.running_var'):
                name = name[:name.rfind('running_var')] + 'moving_variance'
            if name.endswith('conv3.weight'):
                name = name
            if name.endswith('bn3.weight'):
                name = name[:name.rfind('weight')] + 'gamma'
            if name.endswith('bn3.bias'):
                name = name[:name.rfind('bias')] + 'beta'
            if name.endswith('bn3.running_mean'):
                name = name[:name.rfind('running_mean')] + 'moving_mean'
            if name.endswith('bn3.running_var'):
                name = name[:name.rfind('running_var')] + 'moving_variance'
            if name.endswith('fc1.weight'):
                name = name[:name.rfind('_')] + '.fc1.weight'
            if name.endswith('fc1.bias'):
                name = name[:name.rfind('_')] + '.fc1.bias'
            if name.endswith('fc2.weight'):
                name = name[:name.rfind('_')] + '.fc2.weight'
            if name.endswith('fc2.bias'):
                name = name[:name.rfind('_')] + '.fc2.bias'
        param_dict['name'] = name
        param_dict['data'] = Tensor(parameter.numpy())
        new_params_list.append(param_dict)
    save_checkpoint(new_params_list, 'midas_pth.ckpt')


if __name__ == '__main__':
    pytorch2mindspore()
