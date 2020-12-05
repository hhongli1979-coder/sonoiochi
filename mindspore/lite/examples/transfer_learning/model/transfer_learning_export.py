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
"""transfer_learning_export."""

import mindspore as M

class TransferNet(M.nn.Cell):
  def __init__(self, backbone, head):
    super(TransferNet, self).__init__()
    #e = effnet(num_classes=1000)
    #load_checkpoint("efficient_net_b0.ckpt", e)
    #self.backbone = e
    #classifier = M.nn.Dense(1000, num_of_classes)
    #classifier.weight.set_data(M.Tensor(np.random.normal(0, 0.1, classifier.weight.data.shape).astype("float32")))
    #classifier.bias.set_data(M.Tensor(np.zeros(classifier.bias.data.shape, dtype="float32")))
    #self.classifier = classifier
    self.backbone = backbone
    self.head = head
  def construct(self, x):
    x = self.backbone(x)
    x = self.head(x)
    return x

from effnet import effnet
from mindspore.train.serialization import load_checkpoint
import numpy as np
backbone = effnet(num_classes=1000)
load_checkpoint("efficient_net_b0.ckpt", backbone)
head = M.nn.Dense(1000, 10)
head.weight.set_data(M.Tensor(np.random.normal(0, 0.1, head.weight.data.shape).astype("float32")))
head.bias.set_data(M.Tensor(np.zeros(head.bias.data.shape, dtype="float32")))


n = TransferNet(backbone, head)

from mindspore.common.parameter import ParameterTuple
trainable_weights_list = []
trainable_weights_list.extend(n.head.trainable_params())
trainable_weights = ParameterTuple(trainable_weights_list)

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)
batch_size = 32
x=M.Tensor(np.ones((batch_size,3,224,224)), M.float32)
label = M.Tensor(np.zeros([batch_size, 10]).astype(np.float32))

from train_utils import TrainWrap
from mindspore.train.serialization import export
sgd=M.nn.SGD(trainable_weights, learning_rate=0.0015, momentum=0.9, dampening=0.01, weight_decay=0.0, nesterov=False, loss_scale=1.0)
net = TrainWrap(n, optimizer=sgd, weights=trainable_weights)
export(net, x, label, file_name="transfer_learning_tod.mindir", file_format='MINDIR')

print("Exported")

