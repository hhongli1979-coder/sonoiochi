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


import mindspore.nn as nn
import mindspore as ms
import mindspore.ops as ops
import math
import numpy as np

class Loss_fn(nn.Cell):
    def __init__(self):
        super(Loss_fn,self).__init__()

    def construct(self,image,label):

        loss_ = ops.BCEWithLogitsLoss(reduction='mean')
        weight = ops.Ones()((image.shape),ms.float32)
        loss = loss_(image, label,weight,weight)
        
        image = ops.Sigmoid()(image)
        sum_op = ops.ReduceSum(keep_dims=False)
        inter = sum_op(image * label, (2, 3))
        union = sum_op(image + label, (2, 3))
        iou = 1 - (inter + 1) / (union - inter + 1)

        result = (loss+iou).mean() 
        return result
         

class BuildTrainNetwork(nn.Cell):
    def __init__(self,network,loss_fn):
        super(BuildTrainNetwork, self).__init__()
        self.network = network
        self.loss_fn = loss_fn 

    def construct(self,image,label):
        out1,out2,out3,out4,out5 = self.network(image)
        loss1 = self.loss_fn(out1,label)
        loss2 = self.loss_fn(out2,label)
        loss3 = self.loss_fn(out3,label)
        loss4 = self.loss_fn(out4,label)
        loss5 = self.loss_fn(out5,label) 

        loss = loss1 + loss2 + loss3 + loss4 + loss5

        return loss


