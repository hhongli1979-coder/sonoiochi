import os, sys, glob
import time
import argparse

import numpy as np
from PIL import Image
from mindspore.ops import operations as P
import mindspore.dataset as de
from mindspore.dataset.transforms.py_transforms import Compose
import mindspore.dataset.vision.py_transforms as T
import mindspore.nn as nn
from mindspore.nn.loss.loss import L1Loss
import mindspore.ops.functional as F
import mindspore.ops.composite as C

from mindspore.parallel._utils import (_get_device_num, _get_gradients_mean,
                                       _get_parallel_mode)
from mindspore.context import ParallelMode
from mindspore.nn.wrap.grad_reducer import DistributedGradReducer

from mindspore import context
from mindspore import Tensor
from mindspore.train.serialization import save_checkpoint, load_checkpoint, load_param_into_net

from src.config import cityscapes_cfg
from src.dataset import dataset, ToIMG
from src.pix2pix import Generator, Discriminator
from src.loss import SigmoidCrossEntropyWithLogits, GenWithLossCell, DisWithLossCell

class TrainOneStepCell(nn.Cell):
    def __init__(
            self,
            netG: GenWithLossCell,
            netD: DisWithLossCell,
            optim_G: nn.Optimizer,
            optim_D: nn.Optimizer,
            sens=1.0,
            auto_prefix=True,
    ):
        super(TrainOneStepCell, self).__init__(auto_prefix=auto_prefix)
        self.netG = netG
        self.netG.set_grad()
        self.netG.add_flags(defer_inline=True)

        self.netD = netD
        self.netD.set_grad()
        self.netD.add_flags(defer_inline=True)

        self.weights_G = optim_G.parameters
        self.optimizerG = optim_G
        self.weights_D = optim_D.parameters
        self.optimizerD = optim_D

        self.grad = C.GradOperation(get_by_list=True, sens_param=True)

        self.sens = sens

        self.reducer_flag = False
        self.grad_reducer_G = F.identity
        self.grad_reducer_D = F.identity
        self.parallel_mode = _get_parallel_mode()
        if self.parallel_mode in (ParallelMode.DATA_PARALLEL,
                                  ParallelMode.HYBRID_PARALLEL):
            self.reducer_flag = True
        if self.reducer_flag:
            mean = _get_gradients_mean()
            degree = _get_device_num()
            self.grad_reducer_G = DistributedGradReducer(
                self.weights_G, mean, degree)
            self.grad_reducer_D = DistributedGradReducer(
                self.weights_D, mean, degree)

    def trainD(self, real_data, latent_code, loss, loss_net, grad, optimizer,
               weights, grad_reducer):
        sens = P.Fill()(P.DType()(loss), P.Shape()(loss), self.sens)
        grads = grad(loss_net, weights)(latent_code, real_data, sens)
        grads = grad_reducer(grads)
        return F.depend(loss, optimizer(grads))

    def trainG(self, real_data, latent_code, loss, loss_net, grad, optimizer, weights,
               grad_reducer):
        sens = P.Fill()(P.DType()(loss), P.Shape()(loss), self.sens)
        grads = grad(loss_net, weights)(latent_code, real_data, sens)
        grads = grad_reducer(grads)
        return F.depend(loss, optimizer(grads))

    def construct(self, real_data, latent_code):
        loss_G = self.netG(latent_code, real_data)
        g_out = self.trainG(real_data, latent_code, loss_G, self.netG, self.grad,
                            self.optimizerG, self.weights_G,
                            self.grad_reducer_G)

        loss_D = self.netD(latent_code, real_data)
        d_out = self.trainD(real_data, latent_code, loss_D, self.netD, self.grad,
                            self.optimizerD, self.weights_D,
                            self.grad_reducer_D)

        return d_out, g_out


def DataLoader(data, batchsize, shuffle, transform):
    de_dataset = de.GeneratorDataset(data, ["a","b"])
    de_dataset = de_dataset.map(input_columns="a", operations=transform)
    de_dataset = de_dataset.map(input_columns="b", operations=transform)
    if shuffle:
        de_dataset = de_dataset.shuffle(buffer_size=10000)
    de_dataset = de_dataset.batch(batchsize, drop_remainder=True)
    return de_dataset


if __name__ == "__main__":
    print("train")
    parser = argparse.ArgumentParser(description='pix2pix_train')
    parser.add_argument('--dataset_path', type=str, default='cityscapes', help='cityscapes dataset path.')
    parser.add_argument('--output_path', type=str, default='.', help='output path for pix2pix train.')
    args_opt = parser.parse_args()

    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")

    os.makedirs(args_opt.output_path, exist_ok=True)

    transform = Compose([
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5),
                    (0.5, 0.5, 0.5)),
    ])

    cfg = cityscapes_cfg

    train_loader = DataLoader(dataset(args_opt.dataset_path, "train"), cfg.batch_size, shuffle=True, transform=transform)
    val_loader = DataLoader(dataset(args_opt.dataset_path, "val"), cfg.batch_size, shuffle=True, transform=transform)

    netG = Generator()
    netD = Discriminator()

    optim_G = nn.Adam(params=netG.trainable_params(), learning_rate=cfg.lr_rate, beta1=cfg.beta1, beta2=cfg.beta2)
    optim_D = nn.Adam(params=netD.trainable_params(), learning_rate=cfg.lr_rate, beta1=cfg.beta1, beta2=cfg.beta2)

    gan_loss = SigmoidCrossEntropyWithLogits()
    l1_loss = L1Loss()
    gan_loss.add_flags_recursive(fp32=True)
    l1_loss.add_flags_recursive(fp32=True)


    netG_with_loss = GenWithLossCell(netG, netD, gan_loss, l1_loss)
    netD_with_loss = DisWithLossCell(netG, netD, gan_loss)

    net_train = TrainOneStepCell(netG_with_loss, netD_with_loss, optim_G, optim_D)

    netG.set_train()
    netD.set_train()

    toimg = ToIMG()

    if cfg.pre_trained:
        print(cfg.gen_checkpoint_path)
        gen_param_dict = load_checkpoint(cfg.gen_checkpoint_path)
        load_param_into_net(netG, gen_param_dict)
        dis_param_dict = load_checkpoint(cfg.dis_checkpoint_path)
        load_param_into_net(netD, dis_param_dict)


    for epoch in range(cfg.epoch_size):
        G_loss = []
        D_loss = []
        t_end = time.time()
        old_progress = -1

        for i, (a, b) in enumerate(train_loader.create_tuple_iterator()):

            dout, gout = net_train(b, a)

            G_loss.append(gout.asnumpy())
            D_loss.append(dout.asnumpy())

            if (i+1) % 100 == 0:
                time_used = time.time() - t_end
                g_mean = np.mean(G_loss[-10:])
                d_mean = np.mean(D_loss[-10:])
                fps = cfg.batch_size * (i - old_progress) / time_used
                print("\rEpoch %d [%d/%d] [G loss: %f] [D loss: %f] [imgs/sec: %f]" %
                      (epoch+1, i+1, train_loader.get_dataset_size(), g_mean, d_mean, fps))
                with open('{}/detail_log.txt'.format(args_opt.output_path), 'a') as f:
                    print("\rEpoch %d [%d/%d] [G loss: %f] [D loss: %f] [imgs/sec: %f]" %
                      (epoch+1, i+1, train_loader.get_dataset_size(), g_mean, d_mean, fps), file=f)

                t_end = time.time()
                old_progress = i

            if (i+1) == train_loader.get_dataset_size():
                for k, (aa, bb) in enumerate(val_loader.create_tuple_iterator()):
                    a_imgs = toimg(aa)
                    a_data = a_imgs.asnumpy().squeeze()*255
                    a_out = np.zeros([256,256,3])
                    for j in range(3):
                        a_out[:,:,j] = a_data[j,:,:]
                    a_out = Image.fromarray(a_out.astype(np.uint8), mode='RGB')

                    gen_imgs = netG(aa)
                    gen_imgs = toimg(gen_imgs)
                    gen_data = gen_imgs.asnumpy().squeeze()*255
                    gen_out = np.zeros([256,256,3])
                    for j in range(3):
                        gen_out[:,:,j] = gen_data[j,:,:]
                    gen_out = Image.fromarray(gen_out.astype(np.uint8), mode='RGB')

                    b_imgs = toimg(bb)
                    b_data = b_imgs.asnumpy().squeeze()*255
                    b_out = np.zeros([256,256,3])
                    for j in range(3):
                        b_out[:,:,j] = b_data[j,:,:]
                    b_out = Image.fromarray(b_out.astype(np.uint8), mode='RGB')

                    target = Image.new('RGB', (768,256))
                    target.paste(a_out, (0, 0, 256, 256))
                    target.paste(b_out, (256, 0, 512, 256))
                    target.paste(gen_out, (512, 0, 768, 256))
                    target.save('{}/a-b-gen_{}_{}.jpg'.format(args_opt.output_path, epoch+1, k+1))
                    if k == 0:
                        break

        save_checkpoint(netD, '{}/dis_{}.ckpt'.format(args_opt.output_path, epoch+1))
        save_checkpoint(netG, '{}/gen_{}.ckpt'.format(args_opt.output_path, epoch+1))

        with open('{}/log.txt'.format(args_opt.output_path), 'a') as f:
            print("\rEpoch %d [G loss: %f] [D loss: %f] [total_loss: %f]" %
                      (epoch+1, np.mean(G_loss), np.mean(D_loss), np.mean(G_loss)+np.mean(D_loss)), file=f)
