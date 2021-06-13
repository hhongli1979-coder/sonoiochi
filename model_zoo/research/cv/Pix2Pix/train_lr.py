'''
import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
from mindspore.common import dtype as mstype
from mindspore import context
from mindspore.parallel._utils import _get_device_num, _get_gradients_mean, _get_parallel_mode
from mindspore.context import ParallelMode
from mindspore.nn.wrap.grad_reducer import DistributedGradReducer
import os
import numpy as np
import datetime
from generator_model import Generator
from discriminator_model import Discriminator
from loss import D_Loss, D_WithLossCell, G_Loss, G_WithLossCell, TrainOneStepCell
from pix2pix import Pix2Pix
from config import get_args
from pix2pix_dataset import pix2pixDataset, create_train_dataset
from tools import save_losses, save_image, get_lr
from mindspore.train.callback import CheckpointConfig, ModelCheckpoint, _InternalCallbackParam

if __name__ == '__main__':

    args = get_args()

    # 数据
    dataset = pix2pixDataset(root_dir=args.train_data_dir)
    ds = create_train_dataset(dataset)
    print("ds:", ds.get_dataset_size())
    print("ds:", ds.get_col_names())
    print("ds.shape:", ds.output_shapes())
    # print("ds.dtype:", ds)
    steps_per_epoch = ds.get_dataset_size()

    netG = Generator()
    netD = Discriminator()
    pix2pix = Pix2Pix(generator=netG, discriminator=netD)

    d_loss_fn = D_Loss()
    g_loss_fn = G_Loss()
    d_loss_net = D_WithLossCell(backbone=pix2pix, loss_fn=d_loss_fn)
    g_loss_net = G_WithLossCell(backbone=pix2pix, loss_fn=g_loss_fn)

    lr = Tensor(get_lr(
        global_step=80000,
        warmup_epochs=100,
        total_epochs=200,
        steps_per_epoch=400
    ))

    d_opt = nn.Adam(pix2pix.netD.trainable_params(), learning_rate=lr, beta1=0.5, beta2=0.999, loss_scale=4096)
    g_opt = nn.Adam(pix2pix.netG.trainable_params(), learning_rate=lr, beta1=0.5, beta2=0.999, loss_scale=4096)

    train_net = TrainOneStepCell(loss_netD=d_loss_net, loss_netG=g_loss_net, optimizerD=d_opt, optimizerG=g_opt, sens=4096)
    train_net.set_train()

    # save checkpoints
    ckpt_config = CheckpointConfig(save_checkpoint_steps=steps_per_epoch, keep_checkpoint_max=5)
    ckpt_cb = ModelCheckpoint(config=ckpt_config, directory=args.ckpt_dir, prefix='pix2pix_model')

    cb_params = _InternalCallbackParam()
    cb_params.train_network = train_net
    cb_params.batch_num = steps_per_epoch / args.batch_size
    cb_params.epoch_num = args.epoch_num
    # For each epoch
    cb_params.cur_epoch_num = 0
    cb_params.cur_step_num = 0

    # training loop
    G_losses = []
    D_losses = []

    data_loader = ds.create_dict_iterator(output_numpy=True, num_epochs=args.epoch_num)
    print("Starting Training Loop...")
    for epoch in range(args.epoch_num):
        for i, data in enumerate(data_loader):
            input_image = Tensor(data["input_images"])
            target_image = Tensor(data["target_images"])
            # 打印处理后的图片
            # save_image(input_image, './input_image/' + str(i))
            # save_image(target_image, './target_image/' + str(i))
            # print("处理后的图片已保存")

            dis_loss, gen_loss = train_net(input_image, target_image)

            if i % 20 == 0:
                print("================start===================")
                print("Date time: ", datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
                print("epoch: ", epoch + 1, "/", args.epoch_num)
                print("step: ", i, "/", steps_per_epoch)
                print("Dloss: ", dis_loss)
                print("Gloss: ", gen_loss)
                print("=================end====================")

                # save fake_imgs
            if i == steps_per_epoch - 1:
                fake_image = netG(input_image)
                # print(fake_image.shape)
                save_image(fake_image, args.train_fakeimg_dir + str(epoch + 1))
                print("image generated from epoch", epoch + 1, "saved")

            D_losses.append(dis_loss.asnumpy())
            G_losses.append(gen_loss.asnumpy())
            cb_params.cur_step_num = cb_params.cur_step_num + 1

        cb_params.cur_epoch_num = cb_params.cur_epoch_num + 1
        ckpt_cb._save_ckpt(cb_params, True)
        print("epoch", epoch + 1, "saved")
        # save loss
        save_losses(G_losses, D_losses, epoch + 1)
        print("epoch", epoch + 1, "D&G_Losses saved")
        print("epoch", epoch + 1, "finished")

'''
from mindspore import Tensor
import numpy as np

def get_lr_new():
    """
    Learning rate generator.
    For 'linear', we keep the same learning rate for the first <opt.n_epochs> epochs
    and linearly decay the rate to zero over the next <opt.n_epochs_decay> epochs.
    """
    # if args.lr_policy == 'linear':
    lrs = [0.0002] * 400 * 100
    lr_epoch = 0
    for epoch in range(100):
        lr_epoch = 0.0002 * (100 - epoch) / 100
        lrs += [lr_epoch] * 400
    lrs += [lr_epoch] * 400 * (200 - 100 - 100)
    return Tensor(np.array(lrs).astype(np.float32))
    # return args.lr    # 如果 args.lr_policy != 'linear'

if __name__ == '__main__':
    lr = get_lr_new()
    print("lr.size:", lr.size)
    print("lr.shape:", lr.shape)
    # print("当前学习率：", lr[40399])
    # print("当前学习率：", lr[40400])