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
"""ISyNet model"""
import json
import mindspore.nn as nn
from .backbone import CustomBackbone
from .head import CustomHead
from .json_parser_backbone import get_layers

__all__ = ['ISyNet']

class ISyNet(nn.Cell):
    """ISyNet"""
    def __init__(self,
                 num_classes=1000,
                 json_arch_file_backbone='/home/l00506637/git/backboneSearch/archs/jsonArch.json',
                 dropout=0.5,
                 weight_standardization=0,
                 last_bn=0):
        """ Network initialisation """
        super().__init__()
        self.json_backbone_description = json_arch_file_backbone
        self.weight_standardization = weight_standardization
        with open(self.json_backbone_description, "r") as read_file:
            data_backbone = json.load(read_file)
            [backbone_layer_index, out_channels] = get_layers(data_backbone)

        self.backbone = CustomBackbone(data_backbone,
                                       backbone_layer_index,
                                       weight_standardization=self.weight_standardization)
        self.head = CustomHead(num_classes, out_channels, dropout, last_bn)

    def construct(self, *inputs, **kwargs):
        x = inputs[0]
        x = self.backbone(x)
        features = self.head(x)
        return features

    def init_weights(self, mode='fan_in', slope=0):
        """initialization of weights"""
        info_list = []
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                info_list.append(str(m))
                nn.init.kaiming_normal_(m.weight, a=slope, mode=mode)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                info_list.append(str(m))
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                info_list.append(str(m))
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
