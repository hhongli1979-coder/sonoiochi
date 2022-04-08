""" BNN with MCMC  example code """
import sys
import os
import math
import numpy as np

sys.path.append('..')

import conf
from utils import load_uci_boston_housing, save_img, standardize

import mindspore.common.dtype as mstype
import mindspore.nn as nn
import mindspore as ms
from mindspore.ops import operations as P
from mindspore import Tensor, Parameter
from mindspore import context
from mindspore.nn import WithLossCell, TrainOneStepCell
from mindspore.nn import MSELoss
import mindspore.ops as ops

import mindspore.nn.probability.zhusuan as zs


class RawLoss(nn.L1Loss):
    def construct(self, base, target):
        return base

class Net(zs.BayesianNet):
    def __init__(self, x_dim):
        super().__init__()
        self.act1 = nn.ReLU()
        self.act2 = nn.ReLU()
        self.matmul = nn.MatMul()

        self.b = Parameter(Tensor(np.zeros((1,), np.float32)), name = 'b')
        self.reduce_sum = P.ReduceSum(keep_dims=False)
        self.reduce_mean = P.ReduceMean(keep_dims=False)

    def ones(self, shape):
        return self.fill(mstype.float32, shape, 1.)

    def zeros(self, shape):
        return self.fill(mstype.float32, shape, 0.)

    def construct(self, observed):
        nodes = {}
        x = observed['x']
        y = observed['y']
        w0 = observed['w0']
        w1 = observed['w1']
        b0 = observed['b0']
        b1 = observed['b1']

        nodes, _ = self.normal('w0', mean=self.zeros(w0.shape), sd=self.ones(w0.shape) * 0.1, \
                sample_shape=(()), observed=observed, nodes=nodes, reparameterize=False,\
                reduce_sum=(0,1))
        nodes, _ = self.normal('w1', mean=self.zeros(w1.shape), sd=self.ones(w1.shape) * 0.1, \
                sample_shape=(()), observed=observed, nodes=nodes, reparameterize=False,\
                reduce_sum=(0,1))
        nodes, _ = self.normal('b0', mean=self.zeros(b0.shape), sd=self.ones(b0.shape), \
                sample_shape=(()), observed=observed, nodes=nodes, reparameterize=False,
                reduce_sum=(0,))
        nodes, _ = self.normal('b1', mean=self.zeros(b1.shape), sd=self.ones(b1.shape), \
                sample_shape=(()), observed=observed, nodes=nodes, reparameterize=False,\
                reduce_sum=(0,))

        tmp = self.act1(self.matmul(x,nodes['w0'][0]) + b0)
        y_mean = self.matmul(tmp,nodes['w1'][0]) + b1

        print("MSE loss: ", self.reduce_mean((observed["y"] - y_mean) * (observed["y"] - y_mean)))

        nodes, keys = self.normal('y', mean=y_mean, sd=self.ones(y_mean.shape),\
                sample_shape=(()), observed=observed, nodes=nodes, reparameterize=False,\
                reduce_sum=(0,))

        res = 0
        for k in keys:
            res += nodes[k][1]
        return -res

        #return y_mean
        #return  self.fc3(self.act2(self.fc2(self.act1(self.fc1(x)))))
        

class Model(nn.Cell):
    def __init__(self, net, batch_size, x_dim, y_dim):
        super().__init__()
        self.net = net
        self.slice = ops.Slice()
        self.bs = batch_size
        self.x_dim = x_dim
        self.y_dim = y_dim

        self.w0 = Parameter(Tensor(np.random.normal(0,1,(x_dim, 50)), mstype.float32) * 0.1, name='w0')
        self.b0 = Parameter(Tensor(np.zeros((50,), np.float32)), name = 'b0')
        self.w1 = Parameter(Tensor(np.random.normal(0,1, (50, 1)), mstype.float32) * 0.1, name='w1')
        self.b1 = Parameter(Tensor(np.zeros((1,), np.float32)), name = 'b1')

    def construct(self, x):
        _x = self.slice(x, (0,0), (self.bs,self.x_dim))
        _y = self.slice(x, (0,self.x_dim), (self.bs,self.y_dim))
        return self.net({'x':_x, 'y':_y, 'w0':self.w0, 'w1':self.w1, 'b0': self.b0, 'b1': self.b1})

def main():
    #context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    context.set_context(mode=context.PYNATIVE_MODE, device_target='CPU')

    # Load UCI Boston housing data
    data_path = os.path.join(conf.data_dir, "housing.data")
    x_train, y_train, x_valid, y_valid, x_test, y_test = \
        load_uci_boston_housing(data_path)
    x_train = np.vstack([x_train, x_valid])
    y_train = np.hstack([y_train, y_valid])
    y_train = np.reshape(y_train, [-1,1])
    n_train, x_dim = x_train.shape

    # Standardize data
    x_train, x_test, _, _ = standardize(x_train, x_test)
    y_train, y_test, mean_y_train, std_y_train = standardize(
        y_train, y_test)
    
    print('data size: ', len(x_train))

    # Define model parameters
    epoch_size = 5000
    batch_size = 114
    lr = 1e-3

    x_dim = 13
    y_dim = 1

    n_hiddens = [50]
    layer_sizes = [x_dim] + n_hiddens + [1]
    print('layer size: ', layer_sizes)

    network = Net(x_dim)
    network = Model(network, batch_size, x_dim, y_dim)
    net_loss = RawLoss()

    #net_opt = nn.Adam(network.trainable_params(), lr)
    net_opt = zs.SGLD(network.trainable_params(), lr)
    #net_opt = nn.SGD(network.trainable_params(), lr)

    net_with_loss = WithLossCell(network, net_loss)
    net_train = TrainOneStepCell(net_with_loss, net_opt)
    net_train.set_train()

    concat_op = ops.Concat(axis=1)

    for step in range(epoch_size):
        x = Tensor(x_train[0:batch_size], ms.float32)
        y = Tensor(y_train[0:batch_size], ms.float32)
        xy = concat_op((x,y))
        output = net_train(xy,y)
        print("epoch: {}/{}, losses: {}".format(step+1, epoch_size, output.asnumpy(), flush=True))

if __name__ == '__main__':
    main()

