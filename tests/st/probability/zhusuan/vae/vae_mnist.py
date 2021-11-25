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
""" VAE """

import sys
import os
import numpy as np

sys.path.append('..')

from utils import create_dataset, save_img, download_mnist

import mindspore.nn as nn

from mindspore import context
from mindspore import Tensor

from mindspore.ops import composite
from mindspore.ops import operations as P
from mindspore.common import dtype as mstype
from mindspore.train import Model
from mindspore.nn import WithLossCell, TrainOneStepCell

import mindspore.nn.probability.zhusuan as zs

class ReduceMeanLoss(nn.L1Loss):
    def construct(self, base, target):
        # return self.get_loss(x)
        return base

class Generator(zs.BayesianNet):
    """ Generator """
    def __init__(self, x_dim, z_dim, batch_size):
        super().__init__()
        self.x_dim = x_dim
        self.z_dim = z_dim
        self.batch_size = batch_size

        self.fc1 = nn.Dense(z_dim, 500)
        self.act1 = nn.ReLU()
        self.fc2 = nn.Dense(500, 500)
        self.act2 = nn.ReLU()
        self.fc3 = nn.Dense(500, x_dim)
        self.fill = P.Fill()
        self.sigmoid = P.Sigmoid()

    def ones(self, shape):
        return self.fill(mstype.float32, shape, 1.)

    def zeros(self, shape):
        return self.fill(mstype.float32, shape, 0.)

    def construct(self, observed):
        nodes = {}
        z_mean = self.zeros((self.batch_size, self.z_dim))
        z_std = self.ones((self.batch_size, self.z_dim))

        nodes, _ = self.normal('z', mean=z_mean, sd=z_std, sample_shape=(()), \
                               observed=observed, nodes=nodes, reparameterize=False, reduce_sum=(1,))
        z = nodes['z'][0]
        x_mean = composite.clip_by_value\
                    (self.sigmoid(self.fc3(self.act2(self.fc2(self.act1(self.fc1(z)))))), 1e-6, 1 - 1e-6)
        nodes, _ = self.bernoulli('x', probs=x_mean, sample_shape=(()), observed=observed, nodes=nodes,reduce_sum=(1,))
        nodes['x_mean'] = (x_mean, None)
        return nodes, nodes.keys()


class Variational(zs.BayesianNet):
    """ Variational """
    def __init__(self, x_dim, z_dim, batch_size):
        super().__init__()
        self.x_dim = x_dim
        self.z_dim = z_dim
        self.batch_size = batch_size

        self.fc1 = nn.Dense(x_dim, 500)
        self.act1 = nn.ReLU()
        self.fc2 = nn.Dense(500, 500)
        self.act2 = nn.ReLU()
        self.fc3 = nn.Dense(500, z_dim)
        self.fc4 = nn.Dense(500, z_dim)
        self.fill = P.Fill()
        self.exp = P.Exp()

    def ones(self, shape):
        return self.fill(mstype.float32, shape, 1.)

    def zeros(self, shape):
        return self.fill(mstype.float32, shape, 0.)

    def construct(self, observed):
        x = observed['x']
        nodes = {}
        z_logits = self.act2(self.fc2(self.act1(self.fc1(x))))
        z_mean = self.fc3(z_logits)
        z_sd = self.exp(self.fc4(z_logits))
        nodes, _ = self.normal('z', mean=z_mean, sd=z_sd, sample_shape=(()),\
                observed=observed, nodes=nodes, reparameterize=True, reduce_sum=(1,))
        return nodes, nodes.keys()


class Model(nn.Cell):
    def __init__(self, elbo):
        super().__init__()
        self.reshape_op = P.Reshape()
        self.elbo = elbo

    def construct(self, x):
        x = self.reshape_op(x, (32, 32*32))
        return self.elbo({'x': x})


def main():
    # We currently support GRAPH mode with device GPU
    #context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    context.set_context(mode=context.GRAPH_MODE, device_target='CPU')
    epoch_size = 10
    batch_size = 32

    # Replace with your OWN path
    mnist_path = "YOUR/OWN/MNIST/PATH"
    if not os.path.exists(mnist_path):
        download_mnist()
        mnist_path = "data/MNIST"

    repeat_size = 1

    # Define model parameters
    z_dim = 40
    x_dim = 32*32

    generator = Generator(x_dim, z_dim, batch_size)
    variational = Variational(x_dim, z_dim, batch_size)
    elbo = zs.ELBO(generator, variational)
    network = Model(elbo)

    # define loss
    # learning rate setting
    lr = 0.001
    net_loss = ReduceMeanLoss()

    # define the optimizer
    net_opt = nn.Adam(network.trainable_params(), lr)

    ds_train = create_dataset(os.path.join(mnist_path, "train"), batch_size, repeat_size)

    iterator = ds_train.create_tuple_iterator()
    for item in iterator:
        batch_x = P.Reshape()(item[0], (32, 32 * 32))
        break

    net_with_loss = WithLossCell(network, net_loss)
    net = TrainOneStepCell(net_with_loss, net_opt)
    net.set_train()

    print("============== Starting Training ==============")
    for step in range(epoch_size):
        iterator = ds_train.create_tuple_iterator()
        for inputs in iterator:
            output = net(inputs[0],inputs[1])
            print("epoch: {0}/{1}, losses: {2}".format(step + 1, epoch_size, output.asnumpy(), flush=True))

    # Below is the sample code for generating x.
    if not os.path.exists('result'):
        os.mkdir('result')
    save_img(batch_x.asnumpy(), 'result/origin_x.png')
    nodes_q, nodes_q_keys = variational({'x': Tensor(batch_x)})
    loc = nodes_q_keys.index('z')
    z, _ = nodes_q[loc]
    nodes_p, nodes_p_keys = generator({'z': z})
    loc = nodes_p_keys.index('x_mean')
    sample = nodes_p[loc][0].asnumpy()
    save_img(sample, 'result/reconstruct_x.png')

    for i in range(4):
        nodes_p, nodes_p_keys = generator({})
        loc = nodes_p_keys.index('x_mean')
        sample = nodes_p[loc][0].asnumpy()
        samples = sample if i == 0 else np.concatenate([samples, sample], axis=0)
    save_img(samples, 'result/sample_x.png', num=4*batch_size)


if __name__ == '__main__':
    main()
