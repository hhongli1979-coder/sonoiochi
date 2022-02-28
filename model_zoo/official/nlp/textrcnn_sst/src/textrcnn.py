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
"""TextRCNN"""
from mindspore import Tensor
import mindspore.nn as nn
from mindspore.ops import operations as P
import numpy as np
from src.pooling import MaxPool1d

class TextRCNN(nn.Cell):
    """
    TextRCNN architecture
    """
    def __init__(self, config):
        super(TextRCNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size=config.vocab_size, embedding_size=config.wordvec_length, \
                                          use_one_hot=True, embedding_table=config.embed_table)
        self.lstm = nn.LSTM(input_size=config.wordvec_length,
                            hidden_size=config.rnn_hidden_size,
                            num_layers=config.num_layers,
                            has_bias=True,
                            batch_first=False,
                            bidirectional=True,
                            dropout=config.drop_out)
        self.h0 = Tensor(
            np.ones((2 * config.num_layers, config.batch_size, config.rnn_hidden_size)).astype(np.float32))
        self.c0 = Tensor(
            np.ones((2 * config.num_layers, config.batch_size, config.rnn_hidden_size)).astype(np.float32))
        self.concat = P.Concat(axis=2)
        self.transpose = P.Transpose()
        self.tanh = P.Tanh()
        self.squeeze = P.Squeeze(2)
        self.reshape = P.Reshape()
        self.get_shp = P.Shape()
        self.pool = MaxPool1d(kernel_size=config.seq_length, stride=1, pad_mode="valid")
        self.dense1 = nn.Dense(2 * config.rnn_hidden_size + config.wordvec_length, config.text_hidden_size)
        self.dense2 = nn.Dense(config.text_hidden_size, config.num_classes)

    def construct(self, x):
        """
        construct textrcnn architecture
        """
        embed = self.transpose(self.embedding(x), (1, 0, 2))
        left_right, (_, _) = self.lstm(embed, (self.h0, self.c0))
        out = self.concat((embed, left_right))
        out = self.transpose(out, (1, 0, 2))
        out_shape = self.get_shp(out)[-1]
        out = self.reshape(out, (self.get_shp(x)[0] * self.get_shp(x)[1], out_shape))
        out = self.dense1(out)
        hidden_shape = self.get_shp(out)[-1]
        out = self.reshape(out, (self.get_shp(x)[0], self.get_shp(x)[1], hidden_shape))
        out = self.transpose(out, (0, 2, 1))
        out = self.tanh(out)
        out = self.pool(out)
        out = self.squeeze(out)
        out = self.dense2(out)
        return out
