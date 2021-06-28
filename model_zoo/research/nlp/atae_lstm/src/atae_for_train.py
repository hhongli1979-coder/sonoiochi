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
"""AttentionLSTM for training"""
import numpy as np

from mindspore import nn, Tensor, context
from mindspore import ParameterTuple
from mindspore import ops as P
from mindspore.common import dtype as mstype


class NetWithLoss(nn.Cell):
    def __init__(self, model, batch_size=1):
        super(NetWithLoss, self).__init__()
        
        self.batch_size = batch_size
        self.model = model

        self.cast = P.Cast()
        self.transpose = P.Transpose()
        self.trans_matrix = (1, 0)
        self.cross_entropy = nn.BCELoss(reduction='sum')
        self.reduce_sum = P.ReduceSum()

    def construct(self, content, sen_len, aspect, solution, batch_first=True):
        """
        content: (batch_size, 50) int32
        sen_len: (batch_size,) Int32
        aspect: (batch_size,) int32
        solution: (batch_size, 3) Int32
        """

        pred = self.model(content, sen_len, aspect)
        # pred = self.cast(pred, mstype.float32)
        label = self.cast(solution, mstype.float32)

        loss = self.cross_entropy(pred, label)

        return loss


class TrainOneStepCell(nn.Cell):
    def __init__(self, model_with_loss, optimizer, auto_prefix=True):
        super(TrainOneStepCell, self).__init__(auto_prefix=auto_prefix)
        self.model_with_loss = model_with_loss
        self.model_with_loss.set_grad()
        self.model_with_loss.add_flags(defer_inline=True)

        self.weights = ParameterTuple(optimizer.parameters)
        self.grad = P.GradOperation(get_by_list=True, sens_param=True)
        self.optimizer = optimizer

        self.cast = P.Cast()

    def construct(self, content, sen_len, aspect, solution):
        loss = self.model_with_loss(content, sen_len, aspect, solution)
        # sens = P.Fill()(P.DType()(loss), P.Shape()(loss), loss)

        grads = self.grad(self.model_with_loss, self.weights)(content, 
                                                              sen_len, 
                                                              aspect, 
                                                              solution, 
                                                              loss)
        res = P.depend(loss, self.optimizer(grads))
        return res


if __name__ == "__main__":

    from .model import AttentionLstm
    from .load_dataset import load_dataset
    from .config import atae_lstm_cfg as cfg
    context.set_context(device_id=2)
    r = np.load(cfg.word_vector)
    word_vector = r['weight']
    weight = Tensor(word_vector, mstype.float32)

    net = AttentionLstm(cfg, weight)
    net_with_loss = NetWithLoss(net, batch_size=1)

    dataset = load_dataset(input_files=cfg.test_dataset, 
                           batch_size=1)
    for data in dataset.create_dict_iterator():
        content = data['content']
        aspect = data['aspect']
        sen_len = data['sen_len']
        solution = data['solution']
        loss = net_with_loss(content, sen_len, aspect, solution)

        print("loss:", loss)
        assert 1==2
