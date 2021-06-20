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

# import non-mindspore libs
import os
import argparse
import imageio
import itertools
import numpy as np
import matplotlib.pyplot as plt

# import mindspore libs
from mindspore import nn
from mindspore import Tensor
from mindspore import context
from mindspore import ops as ops
from mindspore.context import ParallelMode
from mindspore.common import dtype as mstype
from mindspore.communication.management import init, get_group_size

# import self-defined modules
from src.dataset import create_dataset
from src.ckpt_util import save_ckpt, load_ckpt
from src.model import Generator, Discriminator
from src.cell import GenWithLossCell, DisWithLossCell, TrainOneStepCell


def preLauch():
    # parse the console argument
    parser = argparse.ArgumentParser(description='MindSpore cgan training')
    parser.add_argument("--distribute", type=bool, default=False,
                        help="Run distribute, default is false.")
    parser.add_argument('--device_id', type=int, default=0,
                        help='device id of Ascend (Default: 0)')
    parser.add_argument('--ckpt_dir', type=str,
                        default='ckpt', help='checkpoint dir of CGAN')
    parser.add_argument('--img_s4', type=str, default='imgs4',
                        help='the dir of output img')
    parser.add_argument('--img_gif', type=str, default='gif',
                        help='the dir of output gif')
    parser.add_argument('--dataset', type=str, default='data/MNIST_Data/train',
                        help='dataset dir (default data/MNISt_Data/train)')
    args = parser.parse_args()

    # if not exists 'imgs4', 'gif' or 'ckpt_dir', make it
    if not os.path.exists(args.img_s4):
        os.mkdir(args.img_s4)
    if not os.path.exists(args.img_gif):
        os.mkdir(args.img_gif)
    if not os.path.exists(args.ckpt_dir):
        os.mkdir(args.ckpt_dir)
    # deal with the distribute analyze problem
    if args.distribute:
        device_id = args.device_id
        context.set_context(save_graphs=False,
                            device_id=device_id,
                            device_target="Ascend",
                            mode=context.GRAPH_MODE)
        init()
        args.device_num = get_group_size()
        context.set_auto_parallel_context(gradients_mean=True,
                                          device_num=args.device_num,
                                          parallel_mode=ParallelMode.DATA_PARALLEL)
    else:
        device_id = args.device_id
        args.device_num = 2
        context.set_context(save_graphs=False,
                            mode=context.GRAPH_MODE,
                            device_target="Ascend")
        context.set_context(device_id=device_id)
    return args


def main():
    # before training, we should set some arguments
    args = preLauch()

    # training argument
    batch_size = 128
    input_dim = 100
    epoch_start = 0
    epoch_end = 51
    lr = 0.001

    dataset = create_dataset(args.dataset,
                             flatten_size=28 * 28,
                             batch_size=batch_size,
                             num_parallel_workers=args.device_num)

    # create G Cell & D Cell
    netG = Generator(input_dim)
    netD = Discriminator(batch_size)
    # create WithLossCell
    netG_with_loss = GenWithLossCell(netG, netD)
    netD_with_loss = DisWithLossCell(netG, netD)
    # create optimizer cell
    optimizerG = nn.Adam(netG.trainable_params(), lr)
    optimizerD = nn.Adam(netD.trainable_params(), lr)

    net_train = TrainOneStepCell(netG_with_loss,
                                 netD_with_loss,
                                 optimizerG,
                                 optimizerD)

    netG.set_train()
    netD.set_train()

    latent_code_eval = Tensor(np.random.randn(
        200, input_dim), dtype=mstype.float32)

    label_eval = np.zeros((200, 10))
    for i in range(200):
        j = i // 20
        label_eval[i][j] = 1
    label_eval = Tensor(label_eval, dtype=mstype.float32)

    for epoch in range(epoch_end):
        if os.path.exists(os.path.join(args.ckpt_dir, f"G_{epoch}.ckpt")):
            print(f"===========load ckpt of: epoch{epoch}=============")
            epoch_start = epoch + 1
            load_ckpt(args, netG, netD, epoch)
            print("===========success===========================")
            break

    for epoch in range(epoch_start, epoch_end):
        step = 0
        for data in dataset:
            img = data[0]
            label = data[1]
            img = ops.Reshape()(img, (batch_size, 1, 28, 28))
            latent_code = Tensor(np.random.randn(
                batch_size, input_dim), dtype=mstype.float32)
            dout, gout = net_train(img, latent_code, label)
            step += 1

            if step % 100 == 0:
                print(
                    "epoch {} step {}, d_loss is {:.4f}, g_loss is {:.4f}".format(
                        epoch, step/100, dout.asnumpy(), gout.asnumpy()))

        fig, ax = plt.subplots(10, 20, figsize=(10, 5))
        for digit, num in itertools.product(range(10), range(20)):
            ax[digit, num].get_xaxis().set_visible(False)
            ax[digit, num].get_yaxis().set_visible(False)

        gen_imgs_eval = netG(latent_code_eval, label_eval)
        for i in range(200):
            digit = i // 20
            num = i % 20
            img = gen_imgs_eval[i].asnumpy().reshape((28, 28))
            ax[digit, num].cla()
            ax[digit, num].imshow(img * 127.5 + 127.5, cmap="gray")

        label = 'Epoch {0}'.format(epoch)
        fig.text(0.5, 0.01, label, ha='center')
        fig.tight_layout()
        plt.subplots_adjust(wspace=0.01, hspace=0.01)
        print("===========saving image===========")
        plt.savefig("./imgs4/{}.png".format(epoch))
        print("===========saving model===========")
        save_ckpt(args, netG, netD, epoch)
        print("===========success================")

    images = []
    for epoch in range(epoch_end):
        img_name = "./imgs4/{}.png".format(epoch)
        images.append(imageio.imread(img_name))

    print("===========saving gif=============")
    imageio.mimsave('./gif/lr_10e-4_rn.gif', images, fps=5)
    print("===========success================")
    print("===========train end==============")


if __name__ == '__main__':
    main()
