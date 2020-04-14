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

import mindspore.nn as nn
from mindspore.ops import operations as P
from mindspore.common.initializer import XavierUniform

class BasicConv2d(nn.Cell):
  def __init__(self, in_channel, out_channel, kernel_size, stride=1, pad_mode='same', padding=0):
    super(BasicConv2d, self).__init__()
    self.conv2d = nn.Conv2d(in_channel, out_channel, kernel_size=kernel_size, stride=stride,
                            pad_mode=pad_mode, padding=padding, weight_init=XavierUniform(), has_bias=False)
    self.bn = nn.BatchNorm2d(out_channel, momentum=0.9997, eps=0.001)
    self.relu = nn.ReLU()

  def construct(self, x):
    x = self.conv2d(x)
    x = self.bn(x)
    x = self.relu(x)
    return x


class Mixed_3a(nn.Cell):
  def __init__(self):
    super(Mixed_3a, self).__init__()
    self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, pad_mode='valid')
    self.conv2d = BasicConv2d(64, 96, kernel_size=3, stride=2, pad_mode='valid')
    self.concat = P.Concat(axis=1)

  def construct(self, x):
    x0 = self.maxpool(x)
    x1 = self.conv2d(x)
    out = self.concat((x0, x1))
    return out

class Mixed_4a(nn.Cell):
  def __init__(self):
    super(Mixed_4a, self).__init__()
    self.branch0 = nn.SequentialCell([
      BasicConv2d(160, 64, kernel_size=1, stride=1, pad_mode='same'),
      BasicConv2d(64, 96, kernel_size=3, stride=1, pad_mode='valid')
    ])
    self.branch1 = nn.SequentialCell([
      BasicConv2d(160, 64, kernel_size=1, stride=1, pad_mode='same'),
      BasicConv2d(64, 64, kernel_size=(1, 7), stride=1, pad_mode='same'),
      BasicConv2d(64, 64, kernel_size=(7, 1), stride=1, pad_mode='same'),
      BasicConv2d(64, 96, kernel_size=(3, 3), stride=1, pad_mode='valid')
    ])
    self.concat = P.Concat(axis=1)

  def construct(self, x):
    x0 = self.branch0(x)
    x1 = self.branch1(x)
    out = self.concat((x0, x1))
    return out


class Mixed_5a(nn.Cell):
  def __init__(self):
    super(Mixed_5a, self).__init__()
    self.conv2d = BasicConv2d(192, 192, kernel_size=3, stride=2, pad_mode='valid')
    self.maxpool = nn.MaxPool2d(3, stride=2, pad_mode='valid')
    self.concat = P.Concat(axis=1)

  def construct(self, x):
    x0 = self.conv2d(x)
    x1 = self.maxpool(x)
    out = self.concat((x0, x1))
    return out


  
class Inception_A(nn.Cell):
  def __init__(self):
    super(Inception_A, self).__init__()
    self.branch0 = BasicConv2d(384, 96, kernel_size=1)
    self.branch1 = nn.SequentialCell([
      BasicConv2d(384, 64, kernel_size=1),
      BasicConv2d(64, 96, kernel_size=3)
    ])
    self.branch2 = nn.SequentialCell([
      BasicConv2d(384, 64, kernel_size=1),
      BasicConv2d(64, 96, kernel_size=3),
      BasicConv2d(96, 96, kernel_size=3),
    ])
    self.branch3 = nn.SequentialCell([
      nn.AvgPool2d(3, pad_mode='same'),
      BasicConv2d(384, 96, kernel_size=1)
    ])
    self.concat = P.Concat(axis=1)

  def construct(self, x):
    x0 = self.branch0(x)
    x1 = self.branch1(x)
    x2 = self.branch2(x)
    x3 = self.branch3(x)
    out = self.concat((x0, x1, x2, x3))
    return out


class Inception_B(nn.Cell):
  def __init__(self):
    super(Inception_B, self).__init__()
    self.branch0 = BasicConv2d(1024, 384, kernel_size=1)
    self.branch1 = nn.SequentialCell([
      BasicConv2d(1024, 192, kernel_size=1),
      BasicConv2d(192, 224, kernel_size=(1, 7)),
      BasicConv2d(224, 256, kernel_size=(7, 1)),
    ])
    self.branch2 = nn.SequentialCell([
      BasicConv2d(1024, 192, kernel_size=1),
      BasicConv2d(192, 192, kernel_size=(7, 1)),
      BasicConv2d(192, 224, kernel_size=(1, 7)),
      BasicConv2d(224, 224, kernel_size=1),
      BasicConv2d(224, 256, kernel_size=1)
    ])
    self.branch3 = nn.SequentialCell([
      nn.AvgPool2d(3, stride=1, pad_mode='same'),
      BasicConv2d(1024, 128, kernel_size=1)
    ])
    self.concat = P.Concat(axis=1)
  
  def construct(self, x):
    x0 = self.branch0(x)
    x1 = self.branch1(x)
    x2 = self.branch2(x)
    x3 = self.branch3(x)
    out = self.concat((x0, x1, x2, x3))
    return out


class Inception_C(nn.Cell):
  def __init__(self):
    super(Inception_C, self).__init__()

    self.branch0 = BasicConv2d(1536, 256, kernel_size=1)

    self.branch1_0 = BasicConv2d(1536, 384, kernel_size=1)
    self.branch1_1a = BasicConv2d(384, 256, kernel_size=(1, 3))
    self.branch1_1b = BasicConv2d(384, 256, kernel_size=(3, 1))

    self.branch2_0 = BasicConv2d(1536, 384, kernel_size=1)
    self.branch2_1 = BasicConv2d(384, 448, kernel_size=(3, 1))
    self.branch2_2 = BasicConv2d(448, 512, kernel_size=(1, 3))
    self.branch2_3a = BasicConv2d(512, 256, kernel_size=(1, 3))
    self.branch2_3b = BasicConv2d(512, 256, kernel_size=(3, 1))

    self.branch3 = nn.SequentialCell([
      nn.AvgPool2d(3, stride=1, pad_mode='same'),
      BasicConv2d(1536, 256, kernel_size=1)
    ])

    self.concat = P.Concat(axis=1)
  
  def construct(self, x):
    x0 = self.branch0(x)

    x1_0 = self.branch1_0(x)
    x1_1a = self.branch1_1a(x1_0)
    x1_1b = self.branch1_1b(x1_0)
    x1 = self.concat((x1_1a, x1_1b))

    x2_0 = self.branch2_0(x)
    x2_1 = self.branch2_1(x2_0)
    x2_2 = self.branch2_2(x2_1)
    x2_3a = self.branch2_3a(x2_2)
    x2_3b = self.branch2_3b(x2_2)
    x2 = self.concat((x2_3a, x2_3b))

    x3 = self.branch3(x)

    out = self.concat((x0, x1, x2, x3))
    return out



class Reduction_A(nn.Cell):
  def __init__(self):
    super(Reduction_A, self).__init__()
    self.branch0 = BasicConv2d(384, 384, kernel_size=3, stride=2, pad_mode='valid')
    self.branch1 = nn.SequentialCell([
      BasicConv2d(384, 192, kernel_size=1, stride=1),
      BasicConv2d(192, 224, kernel_size=3, stride=1),
      BasicConv2d(224, 256, kernel_size=3, stride=2, pad_mode='valid')
    ])
    self.branch2 = nn.MaxPool2d(3, stride=2, pad_mode='valid')
    self.concat = P.Concat(axis=1)

  def construct(self, x):
    x0 = self.branch0(x)
    x1 = self.branch1(x)
    x2 = self.branch2(x)
    out = self.concat((x0, x1, x2))
    return out

class Reduction_B(nn.Cell):
  def __init__(self):
    super(Reduction_B, self).__init__()
    self.branch0 = nn.SequentialCell([
      BasicConv2d(1024, 192, kernel_size=1),
      BasicConv2d(192, 192, kernel_size=3, stride=2, pad_mode='valid')
    ])

    self.branch1 = nn.SequentialCell([
      BasicConv2d(1024, 256, kernel_size=1),
      BasicConv2d(256, 256, kernel_size=(1,7), stride=1),
      BasicConv2d(256, 320, kernel_size=(7,1), stride=1),
      BasicConv2d(320, 320, kernel_size=3, stride=2, pad_mode='valid')
    ])

    self.branch2 = nn.MaxPool2d(3, stride=2, pad_mode='valid')
    self.concat = P.Concat(axis=1)

  def construct(self, x):
    x0 = self.branch0(x)
    x1 = self.branch1(x)
    x2 = self.branch2(x)
    out = self.concat((x0, x1, x2))
    return out


class Logits(nn.Cell):
  def __init__(self, num_classes=1001, dropout_keep_prob=0.8):
    super(Logits, self).__init__()
    self.avg_pool = nn.AvgPool2d(8, pad_mode='valid')
    self.dropout = nn.Dropout(keep_prob=dropout_keep_prob)
    self.flatten = P.Flatten()
    self.fc = nn.Dense(1536, num_classes)

  def construct(self, x):
    x = self.avg_pool(x)
    x = self.dropout(x)
    x = self.flatten(x)
    x = self.fc(x)
    return x


class AuxLogits(nn.Cell):
  def __init__(self, num_classes=1001, dropout_keep_prob=0.8):
    super(AuxLogits, self).__init__()
    self.avg_pool = nn.AvgPool2d(5, stride=3, pad_mode='valid')
    self.conv2d_0 = nn.Conv2d(1024, 128, kernel_size=1) # todo
    self.conv2d_1 = nn.Conv2d(128, 768, kernel_size=5, pad_mode='valid') # todo
    self.flatten = P.Flatten()
    self.fc = nn.Dense(768, num_classes)
  
  def construct(self, x):
    x = self.avg_pool(x)
    x = self.conv2d_0(x)
    x = self.conv2d_1(x)
    x = self.flatten(x)
    x = self.fc(x)
    return x


class InceptionV4(nn.Cell):
  def __init__(self, num_classes=1001, dropout_keep_prob=0.8):
    super(InceptionV4, self).__init__()
    # [batch_size, 3, 299, 299]
    self.conv2d_1a = BasicConv2d(3, 32, kernel_size=3, stride=2, pad_mode='valid')
    # [batch_size, 32, 149, 149]
    self.conv2d_2a = BasicConv2d(32, 32, kernel_size=3, stride=1, pad_mode='valid')
    # [batch_size, 32, 147, 147]
    self.conv2d_2b = BasicConv2d(32, 64, kernel_size=3, stride=1)
    # [batch_size, 64, 147, 147]
    self.mix_3a = Mixed_3a()
    # [batch_size, 160, 73, 73]
    self.mix_4a = Mixed_4a()
    # [batch_size, 192, 71, 71]
    self.mix_5a = Mixed_5a()
    # [batch_size, 384, 35, 35]
    self.inception_a = Inception_A()
    self.reduction_a = Reduction_A()
    # [batch_size, 1024, 17, 17]
    self.inception_b = Inception_B()
    self.reduction_b = Reduction_B()
    # [batch_size, 1536, 8, 8]
    self.inception_c = Inception_C()

    self.logits = Logits(num_classes, dropout_keep_prob)
    self.aux_logits = AuxLogits(num_classes)

  def construct(self, x):
    x = self.conv2d_1a(x)
    x = self.conv2d_2a(x)
    x = self.conv2d_2b(x)
    x = self.mix_3a(x)
    x = self.mix_4a(x)
    x = self.mix_5a(x)
    x = self.inception_a(x)
    x = self.inception_a(x)
    x = self.inception_a(x)
    x = self.inception_a(x)
    x = self.reduction_a(x)
    x = self.inception_b(x)
    x = self.inception_b(x)
    x = self.inception_b(x)
    x = self.inception_b(x)
    x = self.inception_b(x)
    x = self.inception_b(x)
    y = self.inception_b(x)   # Mixed_6h
    x = self.reduction_b(y)
    x = self.inception_c(x)
    x = self.inception_c(x)
    x = self.inception_c(x)
    logits = self.logits(x)
    aux_logits = self.aux_logits(y)
    return logits, aux_logits