# -*- coding: utf-8 -*-
# @Author: cyx
# @Date:   2021-03-24 10:06:59
# @Last Modified by:   cyx
# @Last Modified time: 2021-03-24 12:06:59


import mindspore
from mindspore import context
from mindspore.train.callback import Callback,ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor
from mindspore.train.model import Model
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.dataset as ds
from mindspore import Parameter, Tensor
from mindspore.common.initializer import initializer
from mindspore import save_checkpoint
from mindspore.ops import operations as P
from mindspore import context, Tensor, ParameterTuple
from mindspore.common.initializer import TruncatedNormal
from mindspore.context import ParallelMode
from mindspore.communication.management import init, get_rank
from mindspore.train.serialization import load_checkpoint, load_param_into_net

import os
import os.path as osp
import random
import time
import shutil
import sys
import logging
from datetime import datetime
import numpy as np
import argparse
from PIL import Image, ImageOps, ImageStat, ImageDraw
from data_loader import TrainDataLoader
from net import  SiameseRPN,BuildTrainNet,MyTrainOneStepCell
from loss import MultiBoxLoss

sys.path.append('../')

parser = argparse.ArgumentParser(description='Mindspore SiameseRPN Training')

parser.add_argument('--is_parallel', default=False, type=bool, help='whether parallel or not parallel')

parser.add_argument('--is_cloudtrain', default=False, type=bool, help='whether parallel or not parallel')

parser.add_argument('--local_data_path',default=None, help='Location of data.')

parser.add_argument('--train_url',default=None, help='Location of training outputs.')

parser.add_argument('--unzip_mode',default=0, type=int, metavar='N', help='unzip mode:0:no unzip,1:tar,2:unzip')

parser.add_argument('--data_url',default=None, help='Location of data.')

parser.add_argument('--train_path', default=r'/disk1/cyx/data/ytb_vid_filter', metavar='DIR',help='path to dataset')

parser.add_argument('--weight_dir', default='/disk1/cyx/ckpt', metavar='DIR', help='path to weight')

parser.add_argument('--checkpoint_path', default='/disk1/cyx/init/siamRPN-8_1417.ckpt', help='resume')

parser.add_argument('--max_epoches', default=50, type=int, metavar='N', help='number of total epochs to run')

parser.add_argument('--device_id', '--id',default=2, type=int, metavar='N', help='number of total epochs to run')

parser.add_argument('--batche_size', default=32, type=int, metavar='N', help='number of samples in one batche')

parser.add_argument('--lr', default=0.00001, type=float, metavar='LR', help='initial learning rate')

parser.add_argument('--momentum', default=0.9, type=float, metavar='momentum', help='momentum')

parser.add_argument('--weight_decay', '--wd', default=0.0005, type=float, metavar='W', help='weight decay (default: 1e-4)')

parser.add_argument('--check', default=False, type=bool, help='whether to debug')

#add random seed
random.seed(1)
np.random.seed(1)
ds.config.set_seed(1)


def main(args):
    # 设置日志
    LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
    # 设置日志编码格式
    file_handler = logging.FileHandler(filename=datetime.now().date().strftime('%Y-%m-%d') + '.log', encoding='utf-8')
    logging.basicConfig(level=logging.DEBUG, handlers={file_handler}, format=LOG_FORMAT)
    """ train dataloader """
    if not os.path.exists(args.weight_dir):
        os.makedirs(args.weight_dir)

    
    
    """ Model"""
    net = SiameseRPN(groups=args.batche_size)

    """ loss and optimizer """
    criterion = MultiBoxLoss(args.batche_size)

    """ load weights """
     # 查找权重参数
    if args.check:
        print(args.checkpoint_path)
        args.checkpoint_path = os.path.join(args.weight_dir,"alexnet.ckpt")
        print("Load checkpoint Done ")
    # 查找权重参数
    if not args.checkpoint_path == None:
        try:
            param_dict = load_checkpoint(args.checkpoint_path)
            load_param_into_net(net, param_dict)
            cur_epoch = 0
            total_epoch = args.max_epoches - cur_epoch
            
        except:
            start = 0
            print('no checkpoint')
    # dataloader
    data_loader = TrainDataLoader(args.train_path)
    if args.is_parallel:
        # get rank_id and rank_size
        rank_id = get_rank()
        rank_size = int(os.getenv('RANK_SIZE'))
        # create dataset
        dataset = ds.GeneratorDataset(data_loader, ["template", "detection", "label"], shuffle=True,
                                      num_parallel_workers=rank_size, num_shards=rank_size, shard_id=rank_id)
    else:
        dataset = ds.GeneratorDataset(data_loader, ["template", "detection", "label"], shuffle=True)
    dataset = dataset.batch(args.batche_size, drop_remainder=True)

    # 优化器：随机梯度，学习率、
    start_lr = 3e-2
    end_lr = 1e-7
    epoch = args.max_epoches
    net.set_train()
    

    conv_params = list(filter(lambda layer:  'featureExtract.0.' not in layer.name and 'featureExtract.1.' not in layer.name and \
            'featureExtract.4.' not in layer.name and 'featureExtract.5.' not in layer.name and \
                'featureExtract.8.' not in layer.name and 'featureExtract.9.' not in layer.name, net.trainable_params()))

    lr = adjust_learning_rate(start_lr,end_lr, args.max_epoches, dataset.get_dataset_size())
    #特定周期开始
    del lr[0:dataset.get_dataset_size() * cur_epoch]

    optimizer = nn.optim.SGD(learning_rate=lr, params=conv_params, momentum=args.momentum,
                             weight_decay=args.weight_decay)
    
    train_net = BuildTrainNet(net, criterion)
    train_network = MyTrainOneStepCell(train_net, optimizer)
    


    #define Model
    model = Model(train_network)
    loss_cb = LossMonitor()



    class Print_info(Callback):
        def epoch_begin(self, run_context):
            self.epoch_time = time.time()
            cb_params = run_context.original_args()
            epoch = cb_params.cur_epoch_num
            self.tlosses = AverageMeter()

        def epoch_end(self, run_context):
            cb_params = run_context.original_args()
            epoch_seconds = (time.time() - self.epoch_time) * 1000
            print("epoch time: %s, per step time: %s"%(epoch_seconds,epoch_seconds/cb_params.batch_num))
        def step_begin(self, run_context):
            cb_params = run_context.original_args()
            self.step_time = time.time()

        def step_end(self, run_context):
            step_mseconds = (time.time() - self.step_time) * 1000
            cb_params = run_context.original_args()
            loss = cb_params.net_outputs
            self.tlosses.update(loss)
            print("epoch: %s step: %s, loss is %s, avg_loss is %s, step time is %s" % (cb_params.cur_epoch_num, cb_params.cur_step_num, loss,self.tlosses.avg,step_mseconds), flush=True)
    print_cb = Print_info()
    #保存断点配置
    ckpt_cfg = CheckpointConfig(save_checkpoint_steps=dataset.get_dataset_size(), keep_checkpoint_max=51)
    if args.is_cloudtrain:
        ckpt_cb = ModelCheckpoint(prefix='siamRPN', directory=args.train_path+'/ckpt', config=ckpt_cfg)
    else:
        ckpt_cb = ModelCheckpoint(prefix='siamRPN', directory='./ckpt', config=ckpt_cfg)

    if args.checkpoint_path!=None and os.path.exists(args.checkpoint_path):
        model.train(total_epoch , dataset, callbacks= [loss_cb,ckpt_cb,print_cb], dataset_sink_mode=False)
    else:
        model.train(epoch=total_epoch, train_dataset=dataset, callbacks= [loss_cb,ckpt_cb,print_cb], dataset_sink_mode=False)


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count



# 调整学习率，每一循环
def adjust_learning_rate(start_lr,end_lr, total_epochs, steps_pre_epoch):
    lr = np.logspace(np.log10(start_lr), np.log10(end_lr), num=total_epochs)[0]
    gamma = np.logspace(np.log10(start_lr), np.log10(end_lr), num=total_epochs)[1] / \
            np.logspace(np.log10(start_lr), np.log10(end_lr), num=total_epochs)[0]
    lr_each_step = []
    for _ in range(steps_pre_epoch):
        lr_each_step.append(lr)
    """Sets the learning rate to the initial LR decayed 0.9 every 50 epochs"""
    for epoch in range(2, total_epochs + 1):
        lr = lr * gamma
        for _ in range(steps_pre_epoch):
            lr_each_step.append(lr)
    return lr_each_step

if __name__ == '__main__':
    args = parser.parse_args()
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    if not args.is_parallel:
        device_id = args.device_id
        context.set_context(device_id = device_id,mode=context.GRAPH_MODE, device_target="Ascend")
    if args.is_cloudtrain:
        import moxing as mox
        device_id = int(os.getenv('DEVICE_ID') if os.getenv('DEVICE_ID') is not None else 0)
        local_data_path = '/cache/data'
        # adapt to cloud: define distributed local data path
        local_data_path = os.path.join(local_data_path, str(device_id))
        # adapt to cloud: download data from obs to local location
        mox.file.copy_parallel(src_url=parser.parse_args().data_url, dst_url=local_data_path)
        #os.system("mkdir "+local_data_path + '/train')
        tar_command1 = "tar -zxf " + local_data_path + "/ytb_vid_filter.tar.gz -C " + local_data_path + '/train/'  # 解压tar文件
        zip_command1 = "unzip -o -q " + local_data_path + "/train.zip -d " + local_data_path + '/train/'  # 解压zip文件
        args.weight_dir = local_data_path
        if args.unzip_mode ==2:
            os.system(zip_command1)
            local_data_path = local_data_path + '/train'
        elif args.unzip_mode ==1:
            os.system("mkdir " + local_data_path + '/train')
            os.system(tar_command1)
            local_data_path = local_data_path + '/train/ytb_vid_filter'
        args.train_path = local_data_path
    elif args.is_parallel:
        args.train_path = os.getenv('DATA_PATH')
    if args.is_parallel:
        device_id = int(os.getenv('DEVICE_ID'))
        device_num = int(os.getenv('RANK_SIZE'))
        print(device_id)
        if device_num > 1:
            context.set_context(device_id = device_id, mode = context.GRAPH_MODE, device_target = "Ascend")
            context.set_auto_parallel_context(device_num=device_num, parallel_mode=ParallelMode.DATA_PARALLEL,
                                              parameter_broadcast=True,gradients_mean=True)
            init()
    main(args)
    if args.is_cloudtrain:
        mox.file.copy_parallel(src_url=local_data_path+'/ckpt', dst_url=args.train_url + '/ckpt')



