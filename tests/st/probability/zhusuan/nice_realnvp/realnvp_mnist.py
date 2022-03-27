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
""" RealNVP """

import os
import sys

from mindspore import nn
import mindspore.numpy as np
from mindspore import context

from realnvp import RealNVP, Model
from utils import create_dataset, save_img, download_mnist, check_dir
from utils import MyWithLossCell, MyTrainStep


sys.path.append('.')


def main():
    # We currently support GRAPH mode with device GPU

    # hyper-parameters
    batch_size = 32
    epoch_size = 5
    sample_size = 32
    coupling = 6
    lr = 1e-3

    full_dim = 1 * 32 * 32
    mid_dim = 1200
    hidden = 5

    # path that stores the sample result
    path = os.path.join(os.getcwd(), 'results', 'RealNVP')

    # download the dataset
    mnist_path = "YOUR/OWN/MNIST/PATH"
    if not os.path.exists(mnist_path):
        download_mnist()
        mnist_path = "data/MNIST"
    ds_train = create_dataset(os.path.join(mnist_path, "train"), batch_size)

    # run in GRAPH_MODE
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    net_nice = RealNVP(num_coupling=coupling,
                    in_out_dim=full_dim,
                    mid_dim=mid_dim,
                    hidden=hidden)

    # the training process
    net = Model(net_nice)
    optimizer = nn.Adam(params=net.trainable_params(), learning_rate=lr, eps=1e-4)
    net_with_criterion = MyWithLossCell(net)
    train_net = MyTrainStep(net_with_criterion, optimizer)
    train_net.set_train()

    print("============== Starting Training ==============")

    for step in range(epoch_size):
        iterator = ds_train.create_tuple_iterator()
        cnt = 0
        for inputs in iterator:
            output, useless = train_net(inputs[0], inputs[1])
            cnt += 1

            if cnt % 100 == 0:
                print("epoch: {0}/{1}, cnt: {2}, losses: {3}".format(step + 1, epoch_size, cnt, output, flush=True))

            if cnt % 300 == 0:
                check_dir(path)

                samples = net_nice.sample(num=sample_size)
                samples = np.reshape(samples, new_shape=[-1, 1 * 32 * 32])
                cur_file_name = 'sample_epoch{}_cnt_{}.png'.format(step + 1, cnt)
                save_img(samples, os.path.join(path, cur_file_name))

                sample_loss = net_with_criterion(samples, useless)
                print("sample loss: {}".format(sample_loss))


if __name__ == '__main__':
    main()
