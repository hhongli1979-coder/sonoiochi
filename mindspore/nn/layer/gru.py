# Copyright 2020-2021 Huawei Technologies Co., Ltd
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
"""gru"""
import numpy as np
import mindspore.common.dtype as mstype
from mindspore.ops.primitive import constexpr
from mindspore._checkparam import Validator as validator
from mindspore.common.tensor import Tensor
from mindspore.nn.cell import Cell
from mindspore.ops import operations as P

__all__ = ['GRUCell']


@constexpr
def _create_sequence_length(shape):
    num_step, batch_size, _ = shape
    sequence_length = Tensor(np.ones(batch_size, np.int32) * num_step, mstype.int32)
    return sequence_length


@constexpr
def _check_input_dtype(input_dtype, param_name, allow_dtypes, cls_name):
    validator.check_type_name(param_name, input_dtype, allow_dtypes, cls_name)


@constexpr
def _check_input_3d(input_shape, param_name, func_name):
    if len(input_shape) != 3:
        raise ValueError(f"{func_name} {param_name} should be 3d, but got shape {input_shape}")


class GRUCell(Cell):
    r"""
    Applies a single-layer gated recurrent unit (GRU) to an input sequence.

    .. math::

        \begin{array}{ll}
            r_t = \sigma(W_{ir} x_t + b_{ir} + W_{hr} h_{(t-1)} + b_{hr}) \\
            z_t = \sigma(W_{iz} x_t + b_{iz} + W_{hz} h_{(t-1)} + b_{hz}) \\
            n_t = \tanh(W_{in} x_t + b_{in} + r_t * (W_{hn} h_{(t-1)}+ b_{hn})) \\
            h_t = (1 - z_t) * n_t + z_t * h_{(t-1)}
        \end{array}

    where :math:`h_t` is the hidden state at time `t`, :math:`x_t` is the input
    at time `t`, :math:`h_{(t-1)}` is the hidden state of the layer
    at time `t-1` or the initial hidden state at time `0`, and :math:`r_t`,
    :math:`z_t`, :math:`n_t` are the reset, update, and new gates, respectively.
    :math:`\sigma` is the sigmoid function, and :math:`*` is the Hadamard product.

    GRUCell is a single-layer RNN, you can achieve multi-layer RNN by stacking GRUCell.

    Args:
        input_size (int): Number of features of input.
        hidden_size (int):  Number of features of hidden layer.
        has_bias (bool): Whether the cell has bias `b_ih` and `b_hh`. Default: True.
        batch_first (bool): Specifies whether the first dimension of input is batch_size. Default: False.
        dropout (float, int): If not 0, append `Dropout` layer on the outputs of each
            GRU layer except the last layer. Default 0. The range of dropout is [0.0, 1.0].
        bidirectional (bool): Specifies whether this is a bidirectional GRU. If set True,
            number of directions will be 2 otherwise number of directions is 1. Default: False.

    Inputs:
        - **input** (Tensor) - Tensor of shape (seq_len, batch_size, `input_size`).
        - **h** - data type mindspore.float32 and shape (num_directions, batch_size, `hidden_size`).
        - **w** - data type mindspore.float32 and shape (`weight_size`).
          The value of `weight_size` depends on `input_size`, `hidden_size` and `bidirectional`

    Outputs:
        `output`, `h_n`, 'reserve'.
        - **output** (Tensor) - Tensor of shape (seq_len, batch_size, num_directions * `hidden_size`).
        - **h** - A Tensor with shape (num_directions, batch_size, `hidden_size`).
        - **reserve** - reserved

    Raises:
        TypeError: If `input_size` or `hidden_size` or `num_layers` is not an int.
        TypeError: If `has_bias` or `batch_first` or `bidirectional` is not a bool.
        TypeError: If `dropout` is neither a float nor an int.
        ValueError: If `dropout` is not in range [0.0, 1.0].

    Supported Platforms:
        ``CPU``

    Examples:
        >>> net = nn.GRUCell(10, 12, has_bias=True, batch_first=True, bidirectional=False)
        >>> input = Tensor(np.ones((3, 5, 10)).astype(np.float32))
        >>> h = Tensor(np.ones((1, 5, 12)).astype(np.float32))
        >>> w = Tensor(np.random.rand(864).astype(np.float32))
        >>> output, h, _ = net(input, h, w)
        >>> print(output.shape)
        (3, 5, 12)
    """

    def __init__(self,
                 input_size,
                 hidden_size,
                 has_bias=True,
                 batch_first=False,
                 dropout=0,
                 bidirectional=False):
        super(GRUCell, self).__init__()
        self.batch_first = validator.check_value_type("batch_first", batch_first, [bool], self.cls_name)
        self.transpose = P.Transpose()
        self.gru = P.DynamicGRUV2()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.gate_num = 3
        self.wi_start = 0
        self.wi_end = self.gate_num * self.input_size * self.hidden_size
        self.wh_start = self.wi_end
        self.wh_end = self.wh_start + self.gate_num * self.hidden_size * self.hidden_size
        self.bi_start = self.wh_end
        self.bi_end = self.bi_start + self.gate_num * self.hidden_size
        self.bh_start = self.bi_end
        self.bh_end = self.bh_start + self.gate_num * self.hidden_size

    def construct(self, x, h, w):
        wi = w[self.wi_start:self.wi_end].reshape(self.input_size, self.gate_num * self.hidden_size)
        wh = w[self.wh_start:self.wh_end].reshape(self.hidden_size, self.gate_num * self.hidden_size)
        bi = w[self.bi_start:self.bi_end].reshape(1, -1)[0]
        bh = w[self.bh_start:self.bh_end].reshape(1, -1)[0]
        h = h.reshape(h.shape[1], h.shape[2])
        x, h, _, _, _, _ = self.gru(x, wi, wh, bi, bh, None, h)

        return x, h, _
