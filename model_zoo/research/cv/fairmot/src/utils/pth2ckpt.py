<<<<<<< HEAD
=======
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
"""
pth to ckpt
"""
>>>>>>> fcdb695dcc... fix
import torch
from mindspore import Tensor
from mindspore.train.serialization import save_checkpoint


<<<<<<< HEAD
def pth2ckpt(path='dla34-ba72cf86.pth'):
    par_dict = torch.load('fairmot_dla34.pth', map_location='cpu')
    new_params_list = []
    i = 1
    for name in par_dict:
        param_dict = {}
        parameter = par_dict[name]

        if name.endswith('num_batches_tracked'):
            continue
        if 'fc' in name:
            continue
        print(i,name)
=======
def pth2ckpt(path='fairmot_dla34.pth'):
    par_dict = torch.load(path, map_location='cpu')
    new_params_list = []
    for name in par_dict:
        param_dict = {}
        parameter = par_dict[name]
        name = 'base.' + name
>>>>>>> fcdb695dcc... fix
        name = name.replace('level0', 'level0.0', 1)
        name = name.replace('level1', 'level1.0', 1)
        name = name.replace('hm', 'hm_fc', 1)
        name = name.replace('id.0', 'id_fc.0', 1)
        name = name.replace('id.2', 'id_fc.2', 1)
        name = name.replace('reg', 'reg_fc', 1)
        name = name.replace('wh', 'wh_fc', 1)
<<<<<<< HEAD

=======
>>>>>>> fcdb695dcc... fix
        if 'base' in name:
            if name.endswith('.0.weight'):
                name = name[:name.rfind('0.weight')]
                name = name + 'conv.weight'
            elif name.endswith('.1.weight'):
                name = name[:name.rfind('1.weight')]
                name = name + 'batchnorm.gamma'
            elif name.endswith('.1.bias'):
                name = name[:name.rfind('1.bias')]
                name = name + 'batchnorm.beta'
            elif name.endswith('.1.running_mean'):
                name = name[:name.rfind('1.running_mean')]
                name = name + 'batchnorm.moving_mean'
            elif name.endswith('.1.running_var'):
                name = name[:name.rfind('1.running_var')]
                name = name + 'batchnorm.moving_variance'
            elif name.endswith('conv1.weight'):
                name = name[:name.rfind('conv1.weight')]
                name = name + 'conv_bn_act.conv.weight'
            elif name.endswith('bn1.weight'):
                name = name[:name.rfind('bn1.weight')]
                name = name + 'conv_bn_act.batchnorm.gamma'
            elif name.endswith('bn1.bias'):
                name = name[:name.rfind('bn1.bias')]
                name = name + 'conv_bn_act.batchnorm.beta'
            elif name.endswith('bn1.running_mean'):
                name = name[:name.rfind('bn1.running_mean')]
                name = name + 'conv_bn_act.batchnorm.moving_mean'
            elif name.endswith('bn1.running_var'):
                name = name[:name.rfind('bn1.running_var')]
                name = name + 'conv_bn_act.batchnorm.moving_variance'
            elif name.endswith('conv2.weight'):
                name = name[:name.rfind('conv2.weight')]
                name = name + 'conv_bn.conv.weight'
            elif name.endswith('bn2.weight'):
                name = name[:name.rfind('bn2.weight')]
                name = name + 'conv_bn.batchnorm.gamma'
            elif name.endswith('bn2.bias'):
                name = name[:name.rfind('bn2.bias')]
                name = name + 'conv_bn.batchnorm.beta'
            elif name.endswith('bn2.running_mean'):
                name = name[:name.rfind('bn2.running_mean')]
                name = name + 'conv_bn.batchnorm.moving_mean'
            elif name.endswith('bn2.running_var'):
                name = name[:name.rfind('bn2.running_var')]
                name = name + 'conv_bn.batchnorm.moving_variance'
            elif name.endswith('bn.weight'):
                name = name[:name.rfind('bn.weight')]
                name = name + 'bn.gamma'
            elif name.endswith('bn.bias'):
                name = name[:name.rfind('bn.bias')]
                name = name + 'bn.beta'
            elif name.endswith('bn.running_mean'):
                name = name[:name.rfind('bn.running_mean')]
                name = name + 'bn.moving_mean'
            elif name.endswith('bn.running_var'):
                name = name[:name.rfind('bn.running_var')]
                name = name + 'bn.moving_variance'
<<<<<<< HEAD
        if 'actf' in name:
            name = name.replace('ida_0', 'ida_nfs.0')
            name = name.replace('ida_1', 'ida_nfs.1')
            name = name.replace('ida_2', 'ida_nfs.2')
            name = name.replace('proj_1', 'proj.0')
            name = name.replace('proj_2', 'proj.1')
            name = name.replace('proj_3', 'proj.2')
            name = name.replace('node_1', 'node.0')
            name = name.replace('node_2', 'node.1')
            name = name.replace('node_3', 'node.2')
            name = name.replace('up_1', 'up.0')
            name = name.replace('up_2', 'up.1')
            name = name.replace('up_2', 'up.1')
            name = name.replace('up_3', 'up.2')
            name = name.replace('weight', 'gamma')
            name = name.replace('bias', 'beta')
            name = name.replace('running_var', 'moving_variance')
            name = name.replace('running_mean', 'moving_mean')
        elif 'dla_up' in name:
            name = name.replace('ida_0', 'ida_nfs.0')
            name = name.replace('ida_1', 'ida_nfs.1')
            name = name.replace('ida_2', 'ida_nfs.2')
            name = name.replace('proj_1', 'proj.0')
            name = name.replace('proj_2', 'proj.1')
            name = name.replace('proj_3', 'proj.2')
            name = name.replace('node_1', 'node.0')
            name = name.replace('node_2', 'node.1')
            name = name.replace('node_3', 'node.2')
            name = name.replace('up_1', 'up.0')
            name = name.replace('up_2', 'up.1')
            name = name.replace('up_3', 'up.2')
            if 'conv.weight' or 'conv.bias' in name:
                name = name.replace('conv.weight', 'conv.conv.weight')
                name = name.replace('conv.bias', 'conv.conv.bias')
        elif 'ida_up' in name:
            name = name.replace('ida_0', 'ida_nfs.0')
            name = name.replace('ida_1', 'ida_nfs.1')
            name = name.replace('ida_2', 'ida_nfs.2')
            name = name.replace('proj_1', 'proj.0')
            name = name.replace('proj_2', 'proj.1')
            name = name.replace('proj_3', 'proj.2')
            name = name.replace('node_1', 'node.0')
            name = name.replace('node_2', 'node.1')
            name = name.replace('node_3', 'node.2')
            name = name.replace('up_1', 'up.0')
            name = name.replace('up_2', 'up.1')
            name = name.replace('up_3', 'up.2')
            if 'conv.weight' or 'conv.bias' in name:
                name = name.replace('conv.weight', 'conv.conv.weight')
                name = name.replace('conv.bias', 'conv.conv.bias')

        #print(i, name)
        i += 1
        param_dict['name'] = name
        param_dict['data'] = Tensor(parameter.numpy())
        new_params_list.append(param_dict)
    save_checkpoint(new_params_list, '{}_ms.ckpt'.format(path))
pth2ckpt('hrnetv2_w18_imagenet_pretrained.pth')
=======
        param_dict['name'] = name
        param_dict['data'] = Tensor(parameter.numpy())
        new_params_list.append(param_dict)
    save_checkpoint(new_params_list, '{}_ms.ckpt'.format(path[:path.rfind('.pth')]))


pth2ckpt('dla34-ba72cf86.pth')
>>>>>>> fcdb695dcc... fix
