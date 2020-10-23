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
"""lstm"""
import math
import numpy as np
from mindspore._checkparam import Validator as validator
from mindspore.common.initializer import initializer
from mindspore.common.parameter import Parameter
from mindspore.common.tensor import Tensor
from mindspore.common import dtype as mstype
from mindspore.nn.cell import Cell
from mindspore.ops.primitive import constexpr
from mindspore.ops import operations as P


__all__ = ['LSTM', 'LSTMCell', 'StackBidirectionalDynamicRNN']


class LSTM(Cell):
    r"""
    LSTM (Long Short-Term Memory) layer.

    Apply LSTM layer to the input.

    There are two pipelines connecting two consecutive cells in a LSTM model; one is cell state pipeline
    and the other is hidden state pipeline. Denote two consecutive time nodes as :math:`t-1` and :math:`t`.
    Given an input :math:`x_t` at time :math:`t`, an hidden state :math:`h_{t-1}` and an cell
    state :math:`c_{t-1}` of the layer at time :math:`{t-1}`, the cell state and hidden state at
    time :math:`t` is computed using an gating mechanism. Input gate :math:`i_t` is designed to protect the cell
    from perturbation by irrelevant inputs. Forget gate :math:`f_t` affords protection of the cell by forgetting
    some information in the past, which is stored in :math:`h_{t-1}`. Output gate :math:`o_t` protects other
    units from perturbation by currently irrelevant memory contents. Candidate cell state :math:`\tilde{c}_t` is
    calculated with the current input, on which the input gate will be applied. Finally, current cell state
    :math:`c_{t}` and hidden state :math:`h_{t}` are computed with the calculated gates and cell states. The complete
    formulation is as follows.

    .. math::
        \begin{array}{ll} \\
            i_t = \sigma(W_{ix} x_t + b_{ix} + W_{ih} h_{(t-1)} + b_{ih}) \\
            f_t = \sigma(W_{fx} x_t + b_{fx} + W_{fh} h_{(t-1)} + b_{fh}) \\
            \tilde{c}_t = \tanh(W_{cx} x_t + b_{cx} + W_{ch} h_{(t-1)} + b_{ch}) \\
            o_t = \sigma(W_{ox} x_t + b_{ox} + W_{oh} h_{(t-1)} + b_{oh}) \\
            c_t = f_t * c_{(t-1)} + i_t * \tilde{c}_t \\
            h_t = o_t * \tanh(c_t) \\
        \end{array}

    Here :math:`\sigma` is the sigmoid function, and :math:`*` is the Hadamard product. :math:`W, b`
    are learnable weights between the output and the input in the formula. For instance,
    :math:`W_{ix}, b_{ix}` are the weight and bias used to transform from input :math:`x` to :math:`i`.
    Details can be found in paper `LONG SHORT-TERM MEMORY
    <https://www.bioinf.jku.at/publications/older/2604.pdf>`_ and
    `Long Short-Term Memory Recurrent Neural Network Architectures for Large Scale Acoustic Modeling
    <https://static.googleusercontent.com/media/research.google.com/zh-CN//pubs/archive/43905.pdf>`_.

    Args:
        input_size (int): Number of features of input.
        hidden_size (int):  Number of features of hidden layer.
        num_layers (int): Number of layers of stacked LSTM . Default: 1.
        has_bias (bool): Whether the cell has bias `b_ih` and `b_hh`. Default: True.
        batch_first (bool): Specifies whether the first dimension of input is batch_size. Default: False.
        dropout (float, int): If not 0, append `Dropout` layer on the outputs of each
            LSTM layer except the last layer. Default 0. The range of dropout is [0.0, 1.0].
        bidirectional (bool): Specifies whether it is a bidirectional LSTM. Default: False.

    Inputs:
        - **input** (Tensor) - Tensor of shape (seq_len, batch_size, `input_size`).
        - **hx** (tuple) - A tuple of two Tensors (h_0, c_0) both of data type mindspore.float32 or
          mindspore.float16 and shape (num_directions * `num_layers`, batch_size, `hidden_size`).
          Data type of `hx` must be the same as `input`.

    Outputs:
        Tuple, a tuple constains (`output`, (`h_n`, `c_n`)).

        - **output** (Tensor) - Tensor of shape (seq_len, batch_size, num_directions * `hidden_size`).
        - **hx_n** (tuple) - A tuple of two Tensor (h_n, c_n) both of shape
          (num_directions * `num_layers`, batch_size, `hidden_size`).

    Examples:
        >>> net = nn.LSTM(10, 12, 2, has_bias=True, batch_first=True, bidirectional=False)
        >>> input = Tensor(np.ones([3, 5, 10]).astype(np.float32))
        >>> h0 = Tensor(np.ones([1 * 2, 3, 12]).astype(np.float32))
        >>> c0 = Tensor(np.ones([1 * 2, 3, 12]).astype(np.float32))
        >>> output, (hn, cn) = net(input, (h0, c0))
    """

    def __init__(self,
                 input_size,
                 hidden_size,
                 num_layers=1,
                 has_bias=True,
                 batch_first=False,
                 dropout=0,
                 bidirectional=False):
        super(LSTM, self).__init__()
        validator.check_value_type("batch_first", batch_first, [bool], self.cls_name)
        validator.check_positive_int(hidden_size, "hidden_size", self.cls_name)
        validator.check_positive_int(num_layers, "num_layers", self.cls_name)

        self.batch_first = batch_first
        self.transpose = P.Transpose()
        self.lstm = P.LSTM(input_size=input_size,
                           hidden_size=hidden_size,
                           num_layers=num_layers,
                           has_bias=has_bias,
                           bidirectional=bidirectional,
                           dropout=float(dropout))

        weight_size = 0
        gate_size = 4 * hidden_size
        num_directions = 2 if bidirectional else 1
        for layer in range(num_layers):
            input_layer_size = input_size if layer == 0 else hidden_size * num_directions
            increment_size = gate_size * input_layer_size
            increment_size += gate_size * hidden_size
            if has_bias:
                increment_size += 2 * gate_size
            weight_size += increment_size * num_directions
        stdv = 1 / math.sqrt(hidden_size)
        w_np = np.random.uniform(-stdv, stdv, (weight_size, 1, 1)).astype(np.float32)
        self.weight = Parameter(initializer(Tensor(w_np), [weight_size, 1, 1]), name='weight')

    def construct(self, x, hx):
        if self.batch_first:
            x = self.transpose(x, (1, 0, 2))
        h, c = hx
        x, h, c, _, _ = self.lstm(x, h, c, self.weight)
        if self.batch_first:
            x = self.transpose(x, (1, 0, 2))
        return x, (h, c)


class LSTMCell(Cell):
    r"""
    LSTM (Long Short-Term Memory) layer.

    Apply LSTM layer to the input.

    There are two pipelines connecting two consecutive cells in a LSTM model; one is cell state pipeline
    and the other is hidden state pipeline. Denote two consecutive time nodes as :math:`t-1` and :math:`t`.
    Given an input :math:`x_t` at time :math:`t`, an hidden state :math:`h_{t-1}` and an cell
    state :math:`c_{t-1}` of the layer at time :math:`{t-1}`, the cell state and hidden state at
    time :math:`t` is computed using an gating mechanism. Input gate :math:`i_t` is designed to protect the cell
    from perturbation by irrelevant inputs. Forget gate :math:`f_t` affords protection of the cell by forgetting
    some information in the past, which is stored in :math:`h_{t-1}`. Output gate :math:`o_t` protects other
    units from perturbation by currently irrelevant memory contents. Candidate cell state :math:`\tilde{c}_t` is
    calculated with the current input, on which the input gate will be applied. Finally, current cell state
    :math:`c_{t}` and hidden state :math:`h_{t}` are computed with the calculated gates and cell states. The complete
    formulation is as follows.

    .. math::
        \begin{array}{ll} \\
            i_t = \sigma(W_{ix} x_t + b_{ix} + W_{ih} h_{(t-1)} + b_{ih}) \\
            f_t = \sigma(W_{fx} x_t + b_{fx} + W_{fh} h_{(t-1)} + b_{fh}) \\
            \tilde{c}_t = \tanh(W_{cx} x_t + b_{cx} + W_{ch} h_{(t-1)} + b_{ch}) \\
            o_t = \sigma(W_{ox} x_t + b_{ox} + W_{oh} h_{(t-1)} + b_{oh}) \\
            c_t = f_t * c_{(t-1)} + i_t * \tilde{c}_t \\
            h_t = o_t * \tanh(c_t) \\
        \end{array}

    Here :math:`\sigma` is the sigmoid function, and :math:`*` is the Hadamard product. :math:`W, b`
    are learnable weights between the output and the input in the formula. For instance,
    :math:`W_{ix}, b_{ix}` are the weight and bias used to transform from input :math:`x` to :math:`i`.
    Details can be found in paper `LONG SHORT-TERM MEMORY
    <https://www.bioinf.jku.at/publications/older/2604.pdf>`_ and
    `Long Short-Term Memory Recurrent Neural Network Architectures for Large Scale Acoustic Modeling
    <https://static.googleusercontent.com/media/research.google.com/zh-CN//pubs/archive/43905.pdf>`_.

    LSTMCell is a single-layer RNN, you can achieve multi-layer RNN by stacking LSTMCell.

    Args:
        input_size (int): Number of features of input.
        hidden_size (int):  Number of features of hidden layer.
        has_bias (bool): Whether the cell has bias `b_ih` and `b_hh`. Default: True.
        batch_first (bool): Specifies whether the first dimension of input is batch_size. Default: False.
        dropout (float, int): If not 0, append `Dropout` layer on the outputs of each
            LSTM layer except the last layer. Default 0. The range of dropout is [0.0, 1.0].
        bidirectional (bool): Specifies whether this is a bidirectional LSTM. If set True,
            number of directions will be 2 otherwise number of directions is 1. Default: False.

    Inputs:
        - **input** (Tensor) - Tensor of shape (seq_len, batch_size, `input_size`).
        - **h** - data type mindspore.float32 or
          mindspore.float16 and shape (num_directions, batch_size, `hidden_size`).
        - **c** - data type mindspore.float32 or
          mindspore.float16 and shape (num_directions, batch_size, `hidden_size`).
          Data type of `h' and 'c' must be the same of `input`.
        - **w** - data type mindspore.float32 or
          mindspore.float16 and shape (`weight_size`, 1, 1).
          The value of `weight_size` depends on `input_size`, `hidden_size` and `bidirectional`

    Outputs:
        `output`, `h_n`, `c_n`, 'reserve', 'state'.

        - **output** (Tensor) - Tensor of shape (seq_len, batch_size, num_directions * `hidden_size`).
        - **h** - A Tensor with shape (num_directions, batch_size, `hidden_size`).
        - **c** - A Tensor with shape (num_directions, batch_size, `hidden_size`).
        - **reserve** - reserved
        - **state** - reserved

    Examples:
        >>> net = nn.LSTMCell(10, 12, has_bias=True, batch_first=True, bidirectional=False)
        >>> input = Tensor(np.ones([3, 5, 10]).astype(np.float32))
        >>> h = Tensor(np.ones([1, 3, 12]).astype(np.float32))
        >>> c = Tensor(np.ones([1, 3, 12]).astype(np.float32))
        >>> w = Tensor(np.ones([1152, 1, 1]).astype(np.float32))
        >>> output, h, c, _, _ = net(input, h, c, w)
    """

    def __init__(self,
                 input_size,
                 hidden_size,
                 has_bias=True,
                 batch_first=False,
                 dropout=0,
                 bidirectional=False):
        super(LSTMCell, self).__init__()
        self.batch_first = validator.check_value_type("batch_first", batch_first, [bool], self.cls_name)
        self.transpose = P.Transpose()
        self.lstm = P.LSTM(input_size=input_size,
                           hidden_size=hidden_size,
                           num_layers=1,
                           has_bias=has_bias,
                           bidirectional=bidirectional,
                           dropout=float(dropout))

    def construct(self, x, h, c, w):
        if self.batch_first:
            x = self.transpose(x, (1, 0, 2))
        x, h, c, _, _ = self.lstm(x, h, c, w)
        if self.batch_first:
            x = self.transpose(x, (1, 0, 2))
        return x, h, c, _, _

@constexpr
def _create_sequence_length(shape):
    num_step, batch_size, _ = shape
    sequence_length = Tensor(np.ones(batch_size, np.int32) * num_step, mstype.int32)
    return sequence_length

@constexpr
def _get_init_status(i, init_h, init_c):
    offset = i * 2
    init_h = init_h.asnumpy()
    init_c = init_c.asnumpy()
    init_h_fw, init_h_bw = init_h[offset:offset + 1, :, :], init_h[offset + 1:offset + 2, :, :]
    init_c_fw, init_c_bw = init_c[offset:offset + 1, :, :], init_c[offset + 1:offset + 2, :, :]
    return Tensor(init_h_fw), Tensor(init_h_bw), Tensor(init_c_fw), Tensor(init_c_bw)


class StackBidirectionalDynamicRNN(Cell):
    """
    Stacks several dynamic version of bidirectional recurrent neural network layers.
    It shares forward and backward information between layers.
    The combined forward and backward layer outputs are used as input of the next layer.

    Args:
        num_layers (int): Number of layers of stacked bidirectional DynamicRNN.
        input_size (int): Number of features of input.
        hidden_size (int): Number of features of hidden layer.
        init_h (Tensor): A tensor containing the initial hidden state for each element in the batch.
            Tensor of shape (2 * `num_layers`, `batch_size`, `hidden_size`).
        init_c (Tensor): A tensor containing the initial cell state for each element in the batch.
            Tensor of shape (2 * `num_layers`, `batch_size`, `hidden_size`).
        weight (Union[None, tuple(Parameter)]: Number of elements in tuple is 2 * `num_layers`.
            If i is 0 or 1, shape of weight[i] is (`input_size` + `hidden_size`, 4 * `input_size`).
            Otherwise, the shape is (2 * `hidden_size` + `hidden_size`, 4 * `hidden_size`).
            If `None`, each parameter in weight will be initialized as a uniform array, the scale of the array
            is :math:`1 / \text{hidden_size} ** 0.5`. Default: None.
        bias (Union[None, tuple(Parameter)]: Number of elements in tuple is 2 * `num_layers`.
            The shape of each bias[i] is (4 * `hidden_size`).
            If `None`, each parameter in bias will be initialized as a uniform array, the scale of
            the array is :math:`1 / \text{hidden_size} ** 0.5`. Default: None.
        forget_bias (float): An float identifying the forget bias in the op. Default: 0.0.

    Inputs:
        - **input** (Tensor) - Tensor of shape (`num_step`, `batch_size`, `input_size`). Data type must be float16.

    outputs:
        - **output** (Tensor) - A tensor containing the output features from the last layer of the
          recurrent neural network. Tensor of shape (`num_step`, `batch_size`, 2 * `hidden_size`).
        - **hn** (Tensor) -  A tensor containing the last hidden state of both forward and backward layers.
          Tensor of shape (2 * `num_layers`, `batch_size`, `hidden_size`).
        - **cn** (Tensor) - A tensor containing the last cell state of both forward and backward layers.
          Tensor of shape (2 * `num_layers`, `batch_size`, `hidden_size`).

    Examples:
        >>> init_h = Tensor(np.ones([2 * 2, 8, 16]).astype(np.float16))
        >>> init_c = Tensor(np.ones([2 * 2, 8, 16]).astype(np.float16))
        >>> net = nn.StackBidirectionalDynamicRNN(2, 24, 16, init_h, init_c)
        >>> input = Tensor(np.ones([2, 8, 24]).astype(np.float16))
        >>> output, hn, cn = net(input)
        >>> output.shape
        （2, 8, 32)
    """

    def __init__(self, num_layers, input_size, hidden_size, init_h, init_c, weight=None, bias=None, forget_bias=0.0):
        super(StackBidirectionalDynamicRNN, self).__init__()
        self.num_layers = validator.check_positive_int(num_layers, "num_layers", self.cls_name)
        self.input_size = validator.check_positive_int(input_size, "input_size", self.cls_name)
        self.hidden_size = validator.check_positive_int(hidden_size, "hidden_size", self.cls_name)
        self.forget_bias = validator.check_value_type("forget_bias", forget_bias, [float], self.cls_name)
        self.reverse_seq = P.ReverseSequence(batch_dim=1, seq_dim=0)
        self.concat = P.Concat(axis=0)
        self.concat_2dim = P.Concat(axis=2)
        self.cast = P.Cast()
        self.shape = P.Shape()
        scale = 1 / math.sqrt(hidden_size)
        self.init_h = init_h
        self.init_c = init_c
        self.w_list = []
        self.b_list = []
        self.rnns_fw = []
        self.rnns_bw = []
        self.weight_list = tuple(weight) if weight else None
        self.bias_list = tuple(bias) if bias else None
        for i in range(num_layers):
            self.rnns_fw.append(P.DynamicRNN(forget_bias=self.forget_bias))
            self.rnns_bw.append(P.DynamicRNN(forget_bias=self.forget_bias))
            w_shape = input_size if i == 0 else (2 * hidden_size)
            w1_np = np.random.uniform(-scale, scale, (w_shape + hidden_size, 4 * hidden_size)).astype(np.float16)
            w2_np = np.random.uniform(-scale, scale, (w_shape + hidden_size, 4 * hidden_size)).astype(np.float16)
            self.w_list.append(Parameter(
                initializer(Tensor(w1_np), [w_shape + hidden_size, 4 * hidden_size]), name='weight_fw' + str(i)))
            self.w_list.append(Parameter(
                initializer(Tensor(w2_np), [w_shape + hidden_size, 4 * hidden_size]), name='weight_bw' + str(i)))
            b1_np = np.random.uniform(-scale, scale, (4 * hidden_size)).astype(np.float16)
            b2_np = np.random.uniform(-scale, scale, (4 * hidden_size)).astype(np.float16)
            self.b_list.append(Parameter(initializer(Tensor(b1_np), [4 * hidden_size]), name='bias_fw' + str(i)))
            self.b_list.append(Parameter(initializer(Tensor(b2_np), [4 * hidden_size]), name='bias_bw' + str(i)))
        self.w_list = tuple(self.w_list)
        self.b_list = tuple(self.b_list)

    def construct(self, x):
        x = self.cast(x, mstype.float16)
        x_shape = self.shape(x)
        sequence_length = _create_sequence_length(x_shape)
        pre_layer = x
        weight = self.weight_list if self.weight_list else self.w_list
        bias = self.bias_list if self.bias_list else self.b_list
        hn = ()
        cn = ()

        for i in range(self.num_layers):
            offset = i * 2
            weight_fw, weight_bw = weight[offset], weight[offset + 1]
            bias_fw, bias_bw = bias[offset], bias[offset + 1]
            init_h_fw, init_h_bw, init_c_fw, init_c_bw = _get_init_status(i, self.init_h, self.init_c)
            bw_x = self.reverse_seq(pre_layer, sequence_length)
            y, h, c, _, _, _, _, _ = self.rnns_fw[i](pre_layer, weight_fw, bias_fw, None, init_h_fw, init_c_fw)
            y_bw, h_bw, c_bw, _, _, _, _, _ = self.rnns_bw[i](bw_x, weight_bw, bias_bw, None, init_h_bw, init_c_bw)
            y_bw = self.reverse_seq(y_bw, sequence_length)
            pre_layer = self.concat_2dim((y, y_bw))
            hn += (h[-1:, :, :],)
            hn += (h_bw[-1:, :, :],)
            cn += (c[-1:, :, :],)
            cn += (c_bw[-1:, :, :],)
        status_h = self.concat(hn)
        status_c = self.concat(cn)
        return pre_layer, status_h, status_c
