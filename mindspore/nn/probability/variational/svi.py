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
"""Stochastic Variational Inference(SVI)."""
import mindspore.common.dtype as mstype
from mindspore.common.tensor import Tensor
from mindspore.ops import operations as P
from ...wrap.cell_wrapper import TrainOneStepCell


class SVI(object):
    """
    Stochastic Variational Inference(SVI).
    Variational inference casts the inference problem as an optimization. Some distributions over the hidden
    variables that is indexed by a set of free parameters, and then optimize the parameters to make it closest to
    the posterior of interest.

    Args:
        cell_net(Cell): Cell with loss function. Default: None.
        optimizer (Cell): Optimizer for updating the weights. Default: None.
        train_dataset (Dataset): A training dataset iterator. If define `train_dataset`, training graphs will be
                                     initialized. Default: None.
    """

    def __init__(self, cell_net=None, optimizer=None, train_dataset=None):
        self.cell_net = cell_net
        self.optimizer = optimizer
        self.train_dataset = train_dataset
        self.shape = P.Shape()
        self.loss = 0.0

    def train(self, epochs=10):
        """
        Optimize the parameters by training the probability network.

        Args:
            epochs(int): Total number of iterations on the data.
        """
        train_net = TrainOneStepCell(self.cell_net, self.optimizer)
        train_net.set_train()
        for epoch in range(1, epochs+1):
            train_loss = 0
            dataset_size = 0
            for data in self.train_dataset.create_dict_iterator():
                x = Tensor(data['image'], dtype=mstype.float32)
                y = Tensor(data['label'], dtype=mstype.int32)
                dataset_size += len(x)
                loss = train_net(x, y).asnumpy()
                train_loss += loss
            self.loss = train_loss / dataset_size

        model = self.cell_net._backbone
        return model
           
    def get_train_loss(self):
        """
        Return the loss after training.
        """
        return self.loss
