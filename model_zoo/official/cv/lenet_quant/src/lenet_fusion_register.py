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
"""LeNet."""
import mindspore.nn as nn
from mindspore.nn.layer import quant, activation
from mindspore.train.quant.quant import ClientRegister, ClientDiyRegister, ClientDiy, cfg_dict

class LeNet5(nn.Cell):
    """
    Lenet network

    Args:
        num_class (int): Number of classes. Default: 10.

    Returns:
        Tensor, output tensor
    Examples:
        >>> LeNet(num_class=10)

    """
    """
    'ClientRegister'
    
    'conv2d+bn(fold)+act'      0
    'conv2d+bn(fold)'          1
    'conv2d+bn+act'            2
    'conv2d+bn'                3
    'conv2d+act'               4
    'conv2d'                   5   
    """
    """
    'ClientRegister'
    
    'dense+bn+act'/'dense+act'         0
    'dense+bn'/'dense'                 1
    """

    def __init__(self, num_class=10, channel=1):
        super(LeNet5, self).__init__()
        self.type = "fusion"
        self.num_class = num_class

        # change `nn.Conv2d` to `nn.Conv2dBnAct`
        conv1 = nn.Conv2dBnAct(channel, 6, 5, pad_mode='valid', activation='relu')
        cfg_dict['subcell'] = conv1
        cfg_dict['func_mode'] = 4
        self.conv1 = ClientRegister(**cfg_dict)

        conv2 = nn.Conv2dBnAct(6, 16, 5, pad_mode='valid', activation='relu')
        cfg_dict['subcell'] = conv2
        cfg_dict['func_mode'] = 4
        self.conv2 = ClientRegister(**cfg_dict)

        # change `nn.Dense` to `nn.DenseBnAct`
        fc1 = nn.DenseBnAct(16 * 5 * 5, 120, activation='relu')
        cfg_dict['subcell'] = fc1
        cfg_dict['func_mode'] = 0
        self.fc1 = ClientRegister(**cfg_dict)

        fc2 = nn.DenseBnAct(120, 84, activation='relu')
        cfg_dict['subcell'] = fc2
        cfg_dict['func_mode'] = 0
        self.fc2 = ClientRegister(**cfg_dict)

        fc3 = nn.DenseBnAct(84, self.num_class)
        cfg_dict['subcell'] = fc3
        cfg_dict['func_mode'] = 1
        self.fc3 = ClientRegister(**cfg_dict)

        self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()

    def construct(self, x):
        x = self.conv1(x)
        x = self.max_pool2d(x)
        x = self.conv2(x)
        x = self.max_pool2d(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        return x

"""
Example: Diy 1
"""
class Conv2dAct_DIY(nn.Cell):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 pad_mode='same',
                 padding=0,
                 dilation=1,
                 group=1,
                 has_bias=False,
                 activation=None,
                 alpha=0.2):
        super(Conv2dAct_DIY, self).__init__()
        self.conv = quant.Conv2dQuant(in_channels,
                                      out_channels,
                                      kernel_size=kernel_size,
                                      stride=stride,
                                      pad_mode=pad_mode,
                                      padding=padding,
                                      dilation=dilation,
                                      group=group,
                                      has_bias=has_bias,
                                      quant_delay=cfg_dict['quant_delay'][0],
                                      per_channel=cfg_dict['per_channel'][0],
                                      num_bits=cfg_dict['num_bits'][0],
                                      symmetric=cfg_dict['symmetric'][0],
                                      narrow_range=cfg_dict['narrow_range'][0])

        activation = activation.LeakyReLU(alpha)
        self.activation = quant.LeakyReLUQuant(activation=activation,
                                               num_bits=cfg_dict['num_bits'][-1],
                                               quant_delay=cfg_dict['quant_delay'][-1],
                                               per_channel=cfg_dict['per_channel'][-1],
                                               symmetric=cfg_dict['symmetric'][-1],
                                               narrow_range=cfg_dict['narrow_range'][-1])
    def construct(self, x):
        x = self.conv(x)
        x = self.activation(x)
        return x

"""
Example: Diy 2
"""
cfg_dict['subcell'] = nn.Conv2dBnAct(32, 6, 5, pad_mode='valid', activation='relu')
cfg_dict['diy_name'] = 'FakeQuantWithMinMax_diy'
args = ()
ClientDiyRegister(*args, **cfg_dict)

@ClientDiy.register(cfg_dict['diy_name'])
class FakeQuantWithMinMax_diy(nn.Cell):
    pass