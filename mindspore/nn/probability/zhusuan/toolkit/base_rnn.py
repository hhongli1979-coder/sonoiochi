""" -*- encoding: utf-8 -*- """
from mindspore import nn
from mindspore import numpy as mnp
__all__ = ['RNNBase']

class RNNBase(nn.Cell):
    """RNN base model for forcasting and uncertainty prediction.

    Args:
        kernel_type (str, optional): Type of recurrent net. Defaults to 'LSTM' and Currently only supports LSTM kernel.
        input_size (int, optional): Size of rnn input features. Defaults to 128.
        hidden_sizes (list, optional): Number of hidden units per layer. Defaults to [128,64].
        prediction_window_size (int, optional): Prediction window size. Defaults to 10.
        activation (str,optional): The activation func to use for rnn kernel. Can be either ``'tanh'`` or ``'relu'``.
        Default: ``'tanh'``
        dropout_rate (float, optional): Defaults to 0.2.
        variance (bool, optional): Whether to add a variance item at the last layer to estimate uncertainty.
        Default to True.

    Attributes:
        model: rnn model.
    """

    def __init__(
            self,
            kernel_type='LSTM',
            input_size=128,
            hidden_sizes=[128,64],
            prediction_window_size=1,
            dropout_rate=0.2,
            variance=True):
        super().__init__()

        self.kernel_type = kernel_type
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.variance = variance
        self.dropout = nn.Dropout(dropout_rate)
        self.prediction_window_size = prediction_window_size
        # self.device = torch.device(
        #     'cuda' if torch.cuda.is_available() else 'cpu')

        #print(getattr(nn, kernel_type))
        self.rnn_input_layer = getattr(nn, kernel_type)(
            input_size, hidden_sizes[0], num_layers=1, batch_first=True)
        self.rnn_hidden_layers = nn.CellList([getattr(nn, kernel_type)(
            hidden_sizes[i], hidden_sizes[i+1], num_layers=1, batch_first=True) for i in range(len(hidden_sizes)-1)])

        self.pre_mean = nn.Dense(hidden_sizes[-1], prediction_window_size)
        self.get_var = nn.Dense(hidden_sizes[-1], prediction_window_size)

    def construct(self, X):
        in_size, _ , _ = X.shape
        state = self.init_hidden_state(in_size, self.hidden_sizes[0])
        output, state_hidden = self.rnn_input_layer(X, state)
        output = self.dropout(output)
        for i in range(len(self.hidden_sizes)-1):
            state = self.init_hidden_state(in_size, self.hidden_sizes[i+1])
            output, state_hidden = self.rnn_hidden_layers[i](output, state)
            output = self.dropout(output)
        #print(type(state_hidden), state_hidden[0].shape,state_hidden[0].shape,output.shape)
        pre_mean = self.pre_mean(state_hidden[0].squeeze(0))
        if self.variance:
            pre_var = self.get_var(state_hidden[0].squeeze(0))
            return pre_mean.reshape(len(pre_mean), self.prediction_window_size), \
                pre_var.reshape(len(pre_var), self.prediction_window_size)
        return pre_mean.reshape(len(pre_mean), self.prediction_window_size)

    def init_hidden_state(self, in_size, out_size):
        # hidden_state = Tensor(
        #     np.ones([1, in_size, out_size]).astype(np.float32))
        # cell_state = Tensor(np.ones([1, in_size, out_size]).astype(np.float32))
        hidden_state = mnp.ones([1, in_size, out_size]).astype(mnp.float32)

        cell_state = mnp.ones([1, in_size, out_size]).astype(mnp.float32)
        return hidden_state, cell_state


# test_model = rnn_base('LSTM', 10, [128])
# input = Tensor(np.ones([20, 5, 10]).astype(np.float32))
# x = test_model(input)
# print(x)
