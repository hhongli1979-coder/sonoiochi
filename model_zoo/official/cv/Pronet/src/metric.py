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

from mindspore import nn
from .PrototypicalLoss import prototypical_loss_or_acc
from .parser_util import get_parser

options = get_parser().parse_args()

class PrototyAccLoss(nn.Metric):
    """
    Define accuracy metric for prototype network.
    """
    def __init__(self, device_target='Ascend'):
        super(PrototyAccLoss).__init__()
        self.device_target = device_target


    def clear(self):
        self._acc = 0
        self._loss = 0

    def update(self, *inputs):
        # if len(inputs) != 2:
        #     raise ValueError('WarpCTCAccuracy need 2 inputs (y_pred, y), but got {}'.format(len(inputs)))
        out = prototypical_loss_or_acc(inputs[0], inputs[1], options.num_support_val)
        # self._acc, self._loss = float(prototypical_loss_or_acc(inputs[0], inputs[1], options.num_support_tr)[1].asnumpy()), float(prototypical_loss_or_acc(inputs[0], inputs[1], options.num_support_tr)[1].asnumpy())
        self._acc += float(out[1].asnumpy())
        self._loss += float(out[0].asnumpy())
    def eval(self):
        return self._loss/100, self._acc/100
