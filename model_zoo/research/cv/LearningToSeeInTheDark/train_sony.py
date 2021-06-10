from __future__ import division
import mindspore
from mindspore.ops import composite as C
import mindspore.nn as nn
from mindspore import context, Model
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor
from mindspore.nn.metrics import Accuracy
from mindspore.nn.loss import L1Loss
from mindspore.nn.dynamic_lr import piecewise_constant_lr as pc_lr
from mindspore.nn.dynamic_lr import warmup_lr
import mindspore.dataset as ds
import mindspore.ops as o
from mindspore.communication.management import init, get_rank, get_group_size
from mindspore.context import ParallelMode
import mindspore.nn as nn
import mindspore.ops.operations as P
import mindspore.ops.functional as F
import argparse as arg
import os, time, scipy.io, sys
import pip
import h5py
import numpy as np
import glob
from unet_parts import DoubleConv, Down, Up, OutConv
from mindspore.common.tensor import Tensor
from myutils import GNMTTrainOneStepWithLossScaleCell, WithLossCell
from mindspore.nn.loss.loss import _Loss
from mindspore.parallel._utils import (_get_device_num, _get_gradients_mean,
                                       _get_parallel_mode)
from mindspore.nn.wrap.grad_reducer import DistributedGradReducer
from mindspore.context import ParallelMode, get_auto_parallel_context
from mindspore.train.callback import Callback, SummaryCollector
from mindspore.train.summary import SummaryRecord
from mindspore.dataset.vision.c_transforms import RandomHorizontalFlip, RandomVerticalFlip
from mindspore.train.loss_scale_manager import FixedLossScaleManager, DynamicLossScaleManager



class UNet(nn.Cell):
    def __init__(self, n_channels, n_classes):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.inc = DoubleConv(n_channels, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        self.down4 = Down(256, 512)
        self.up1 = Up(512, 256)
        self.up2 = Up(256, 128)
        self.up3 = Up(128, 64)
        self.up4 = Up(64, 32)
        self.outc = OutConv(32, n_classes)

    def construct(self, x):
        # o.print(x)
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits


def pack_raw(raw):
    # pack Bayer image to 4 channels
    # im = raw.raw_image_visible.astype(np.float32)      # 已经过预处理执行
    im = np.maximum(raw - 512, 0) / (16383 - 512)  # subtract the black level

    im = np.expand_dims(im, axis=2)
    img_shape = im.shape
    H = img_shape[0]
    W = img_shape[1]

    out = np.concatenate((im[0:H:2, 0:W:2, :],  # 取从0到H-1和W-1，步长为2，下同
                          im[0:H:2, 1:W:2, :],
                          im[1:H:2, 1:W:2, :],
                          im[1:H:2, 0:W:2, :]), axis=2)
    return out


def get_dataset(input_dir1, gt_dir1, train_ids1, num_shards=None, shard_id=None):
    input_final_data = []
    gt_final_data = []
    print('=======================================================================================================')
    for train_id in train_ids1:
        in_files = glob.glob(input_dir1 + '%05d_00*.hdf5' % train_id)

        gt_files = glob.glob(gt_dir1 + '%05d_00*.hdf5' % train_id)
        gt_path = gt_files[0]
        gt_fn = os.path.basename(gt_path)
        gt_exposure = float(gt_fn[9: -6])
        gt = h5py.File(gt_path, 'r')
        gt_rawed = gt.get('gt')[:]
        gt_image = np.expand_dims(np.float32(gt_rawed / 65535.0), axis=0)
        gt_image = gt_image.transpose([0, 3, 1, 2])

        ll = len(in_files)            # label重复次数
        for in_path in in_files:       # 复写label
            gt_final_data.append(gt_image[0])

            in_fn = os.path.basename(in_path)
            in_exposure = float(in_fn[9: -6])
            ratio = min(gt_exposure / in_exposure, 300)
            im = h5py.File(in_path, 'r')
            in_rawed = im.get('in')[:]
            input_image = np.expand_dims(pack_raw(in_rawed), axis=0) * ratio
            input_image = np.float32(input_image)
            input_image = input_image.transpose([0, 3, 1, 2])
            input_final_data.append(input_image[0])
    data = (input_final_data, gt_final_data)
    dataset = ds.NumpySlicesDataset(data, ['input', 'label'], shuffle=False, num_shards=num_shards, shard_id=shard_id)
    return dataset


def dynamic_lr(steps_per_epoch, warmup_epochs):   # if warmup, plus warmup_epochs
    milestone = [(1200 + warmup_epochs)* steps_per_epoch,
                 (1300 + warmup_epochs) * steps_per_epoch,
                 (1700 + warmup_epochs) * steps_per_epoch,
                 (2500 + warmup_epochs) * steps_per_epoch]
    learning_rates = [3e-4, 1e-5, 3e-6, 1e-6]
    lrs = pc_lr(milestone, learning_rates)
    return lrs


def RandomCropAndFlip(image, label):
    #print(np.shape(image), np.shape(label))
    ps = 512
    # random crop
    h = image.shape[1]
    w = image.shape[2]
    xx = np.random.randint(0, h - ps)
    yy = np.random.randint(0, w - ps)
    image = image[:, xx:xx + ps, yy:yy + ps]
    label = label[:, xx * 2:xx * 2 + ps * 2, yy * 2:yy * 2 + ps * 2]
    # random flip
    if np.random.randint(2) == 1:  # random flip
        image = np.flip(image, axis=1)
        label = np.flip(label, axis=1)
    if np.random.randint(2) == 1:
        image = np.flip(image, axis=2)
        label = np.flip(label, axis=2)
    if np.random.randint(2) == 1:  # random transpose
        image = np.transpose(image, (0, 2, 1))
        label = np.transpose(label, (0, 2, 1)) 
    image = np.minimum(image, 1.0)  # 数据大于1的归一，小于一的不动

    return image, label


if __name__ == "__main__":

    parser = arg.ArgumentParser(description='Mindspore SID Example')
    parser.add_argument('--device_target', default='Ascend',
                        help='device where the code will be implemented')
    parser.add_argument('--data_url', required=True, default=None, help='Location of data')
    parser.add_argument('--pre_trained', required=False, default=None, help='ckpt file path')
    # parser.add_argument('--train_url', required=True, default=None, help='location of training outputs')
    args = parser.parse_args()
    #
    context.set_context(mode=context.GRAPH_MODE, device_target=args.device_target)
    context.set_context(reserve_class_name_in_scope=False)
    device_num = int(os.getenv('RANK_SIZE'))
    device_id = int(os.getenv('DEVICE_ID'))
    context.set_context(device_id=device_id, enable_auto_mixed_precision=True)
    context.set_auto_parallel_context(device_num=device_num, parallel_mode=ParallelMode.DATA_PARALLEL,
                                      gradients_mean=True)
    init()

    local_data_path = args.data_url
    # 数据和模型保存路径
    # input_dir = '/cache/data_path/short/'
    # gt_dir = '/cache/data_path/long/'
    input_dir = os.path.join(local_data_path, 'short/')
    gt_dir = os.path.join(local_data_path, 'long/')
    train_output_dir = './'

    # 获得训练数据ID
    train_fns = glob.glob(gt_dir + '0*.hdf5')   # 所有训练数据(以0开头)文件名
    train_ids = [int(os.path.basename(train_fn)[0:5]) for train_fn in train_fns]

    total_epochs = 3000
    warmup_epochs = 500
    net = UNet(4, 12)
    net_loss = L1Loss()
    net = WithLossCell(net, net_loss)
    
    dataset = get_dataset(input_dir, gt_dir, train_ids, num_shards=device_num, shard_id=device_id)
    transform_list = [RandomCropAndFlip]
    dataset = dataset.map(transform_list, input_columns=['input', 'label'], output_columns=['input', 'label'])
    dataset = dataset.shuffle(buffer_size=161)
    dataset = dataset.batch(batch_size=8, drop_remainder=True)
    batches_per_epoch = dataset.get_dataset_size()

    lr_warm = warmup_lr(learning_rate=3e-4, total_step=warmup_epochs * batches_per_epoch,
                        step_per_epoch=batches_per_epoch, warmup_epoch=warmup_epochs)
    lr = dynamic_lr(batches_per_epoch, warmup_epochs)
    lr = lr_warm + lr[warmup_epochs:]
    # lr = np.split(lr, [1000, ], axis=1)
    # lr = np.hstack((lr_warm, lr))
    net_opt = nn.Adam(net.trainable_params(), lr)
    scale_manager = DynamicLossScaleManager()
    net = GNMTTrainOneStepWithLossScaleCell(net, net_opt, scale_manager.get_update_cell())

    from mindspore.train.serialization import load_checkpoint, load_param_into_net
    ckpt_dir = args.pre_trained
    if ckpt_dir is not None:
        param_dict = load_checkpoint(ckpt_dir)
        load_param_into_net(net, param_dict)
    model = Model(net)

    loss_cb = LossMonitor()  # 在屏幕上打印loss值
    time_cb = TimeMonitor(data_size=4)
    config_ck = CheckpointConfig(save_checkpoint_steps=100*batches_per_epoch, keep_checkpoint_max=100)
    ckpoint_cb = ModelCheckpoint(prefix='sony_trained_net', directory=train_output_dir, config=config_ck)
    # summary_co = SummaryCollector(summary_dir='./summary_dir', collect_freq=10)
    # summary_record.add_value('loss', 'grad')

    # callbacks_list = [ckpoint_cb, loss_cb, time_cb, summary_co]
    callbacks_list = [ckpoint_cb, loss_cb, time_cb]
    model.train(epoch=total_epochs, train_dataset=dataset,
                callbacks=callbacks_list,
                dataset_sink_mode=True)







