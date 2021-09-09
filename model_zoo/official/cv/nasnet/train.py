# Copyright 2020-2021 Huawei Technologies Co., Ltd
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
"""train imagenet."""
import argparse
import ast
import os
import time

from collections import OrderedDict

import mindspore
import mindspore.nn as nn
from mindspore import Tensor
from mindspore import context
from mindspore.context import ParallelMode
from mindspore.communication.management import init, get_rank, get_group_size
from mindspore.nn.optim.rmsprop import RMSProp
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor
from mindspore.train.model import Model
from mindspore.train.serialization import load_checkpoint, load_param_into_net
from mindspore.common import set_seed
from mindspore.common import dtype as mstype

from mindspore.train.callback import Callback

from src.config import nasnet_a_mobile_config_gpu, nasnet_a_mobile_config_ascend
from src.dataset import create_dataset
from src.nasnet_a_mobile import NASNetAMobile, NASNetAMobileWithLoss
from src.lr_generator import get_lr

best_acc = 0.0
best_epoch = 0

class EvalCallBack(Callback):
    
    def __init__(self, train_net, train_model, eval_net, eval_model, eval_dataset,
                 eval_per_epochs, train_batches_per_epoch, 
                 is_modelarts, is_distributed, config):
        self.train_net = train_net
        self.train_model = train_model
        self.eval_net = eval_net
        self.eval_model = eval_model
        self.eval_dataset = eval_dataset
        self.eval_per_epochs = eval_per_epochs
        self.train_batches_per_epoch = train_batches_per_epoch
        self.is_modelarts = is_modelarts
        self.is_distributed = is_distributed
        self.config = config
        self.device_target = mindspore.context.get_context("device_target")

    def epoch_end(self, run_context):
        global best_acc
        global best_epoch
        
        cb_param = run_context.original_args()
        cur_epoch = cb_param.cur_epoch_num

        device_id = mindspore.context.get_context("device_id")
        if self.is_modelarts:
           save_ckpt_path = self.config.output_path + '/' + str(device_id)
           device_0_ckpt_path = self.config.output_path + '/0'
        else:
           save_ckpt_path = os.path.join(self.config.ckpt_path, 'ckpt_' + str(device_id))
           if self.device_target == 'GPU':
               device_0_ckpt_path = os.path.join(self.config.ckpt_path, 'ckpt_0')
           else:
               device_0_ckpt_path = os.path.joint('../train_parallel0',self.config.ckpt_path, 'ckpt_0') 
        log_filename = os.path.join(save_ckpt_path , 'log_' + str(device_id) + '.txt' )

        fp = open(log_filename,'at+')

        if cur_epoch % self.eval_per_epochs == 0:
           checkpoint_filename = "nasnet-a-mobile-rank"+ str(device_id) +  "-" + str(cur_epoch)
           checkpoint_filename += "_" + str(self.train_batches_per_epoch) + ".ckpt"
           checkpoint_filename = os.path.join(save_ckpt_path, checkpoint_filename)

           if not os.path.exists(checkpoint_filename):
               print(checkpoint_filename, " is not exist.")
               print(checkpoint_filename, " is not exist.", file=fp)
               return

           ckpt = load_checkpoint(checkpoint_filename)

           parameter_dict = OrderedDict()
           for name in ckpt:
               new_name = name
               if new_name.startswith("network."):
                  new_name = new_name.replace("network.", "")
               parameter_dict[new_name] = ckpt[name]
           load_param_into_net(self.eval_net, parameter_dict , strict_load=False)

           acc = self.eval_model.eval(self.eval_dataset, dataset_sink_mode=True)
           print(acc , " previous best_acc is ", int(best_acc*10000)/10000.0, " at epoch ", best_epoch,
                 " on device ", device_id)
           print("epoch: ", cur_epoch, acc, " previous best_acc is ", int(best_acc*10000)/10000.0,
                 " at epoch ", best_epoch , " on device ", device_id , file= fp)

           if acc['acc'] > best_acc:
              best_acc = acc['acc']
              best_epoch = cur_epoch
              checkpoint_filename = 'best_acc_device_' + str(device_id) +'.ckpt'
              checkpoint_filename = save_ckpt_path + '/' + checkpoint_filename
              mindspore.save_checkpoint( self.eval_net , checkpoint_filename)
              print("*******************************************")
              print("*******************************************", file= fp)

        if device_id != 0 and self.is_distributed:
           checkpoint_filename = "nasnet-a-mobile-rank0-" + str(cur_epoch) 
           checkpoint_filename += "_" + str(self.train_batches_per_epoch) +'.ckpt'
           checkpoint_filename = os.path.join(device_0_ckpt_path, checkpoint_filename)
           if os.path.exists(checkpoint_filename):
              ckpt = load_checkpoint(checkpoint_filename)
              load_param_into_net(self.train_net, ckpt, strict_load=False)
              self.train_net.set_train()
           else:
              print(checkpoint_filename, " is not exist")
              print(checkpoint_filename, " is not exist", file= fp)
        fp.close()
              
if __name__ == '__main__':
    start_time = time.time()

    parser = argparse.ArgumentParser(description='image classification training')
    parser.add_argument('--dataset_path', type=str, default='../imagenet', help='Dataset path')
    parser.add_argument('--resume', type=str, default='',
                        help='resume training with existed checkpoint')
    parser.add_argument('--is_distributed', type=ast.literal_eval, default=False,
                        help='distributed training')
    parser.add_argument('--platform', type=str, default='Ascend', choices=('Ascend', 'GPU'),
                        help='run platform')

    parser.add_argument('--device_id', type=int, default=0, help='device id(Default:0)')

    parser.add_argument('--is_modelarts', type=ast.literal_eval, default=False)
    parser.add_argument('--data_url', type=str, default=None, help='Dataset path for modelarts')
    parser.add_argument('--train_url', type=str, default=None, help='Output path for modelarts')

    parser.add_argument('--use_pynative_mode', type=ast.literal_eval, default=False,
                        help='whether to use pynative mode for device(Default: False)')

    parser.add_argument('--overwrite_config', type=ast.literal_eval, default=False,
                        help='whether to overwrite the config according to the arguments')
    #when the overwrite_config == True , the following argument will be written to config
    parser.add_argument('--epoch_size', type=int, default=600,
                        help='Epoches for trainning(default:600)')
    parser.add_argument('--num_classes', type=int, default=1000, help='number of classes')

    args_opt = parser.parse_args()

    is_modelarts = args_opt.is_modelarts

    if args_opt.platform == 'GPU':
        config = nasnet_a_mobile_config_gpu
    else:
        config = nasnet_a_mobile_config_ascend

    if args_opt.overwrite_config:
        config.epoch_size = args_opt.epoch_size
        config.num_classes = args_opt.num_classes

    print('epoch_size = ', config.epoch_size, ' num_classes = ', config.num_classes)

    set_seed(config.random_seed)

    if args_opt.use_pynative_mode:
        context.set_context(mode=context.PYNATIVE_MODE, device_target=args_opt.platform)
    else:
        context.set_context(mode=context.GRAPH_MODE, device_target=args_opt.platform, save_graphs=False)

    # init distributed
    if args_opt.is_distributed:
        if args_opt.platform == 'GPU':
            init("nccl")
            parallel_mode = ParallelMode.DATA_PARALLEL
            context.set_auto_parallel_context(parallel_mode=parallel_mode, device_num=config.group_size,
                                              gradients_mean=True)
        else:
            init()
            parallel_mode = ParallelMode.DATA_PARALLEL
            context.set_auto_parallel_context(parallel_mode=parallel_mode, device_num=config.group_size,
                                              gradients_mean=True)
        device_id = get_rank()
        config.group_size = get_group_size()
    else:
        device_id = args_opt.device_id
        config.group_size = 1
        context.set_context(device_id=device_id)
    rank_id = device_id
    config.rank = rank_id
    print('rank_id = ', rank_id, ' group_size = ', config.group_size)

    resume = args_opt.resume
    if args_opt.is_modelarts:
        # download dataset from obs to cache
        import moxing
        dataset_path = '/cache/dataset'
        if args_opt.data_url.find('/train/') > 0:
            dataset_path += '/train/'
        moxing.file.copy_parallel(src_url=args_opt.data_url, dst_url=dataset_path)

        # download the checkpoint from obs to cache
        if resume != '':
            base_name = os.path.basename(resume)
            dst_url = '/cache/checkpoint/' + base_name
            moxing.file.copy_parallel(src_url=resume, dst_url=dst_url)
            resume = dst_url

        # the path for the output of training
        save_checkpoint_path = '/cache/train_output/ckpt_' + str(device_id) + '/'
    else:
        dataset_path = args_opt.dataset_path
        save_checkpoint_path = os.path.join(config.ckpt_path, 'ckpt_' + str(config.rank) + '/')

    # dataloader
    if dataset_path.find('/train') > 0:
        dataset_train_path = dataset_path
    else:
        dataset_train_path = os.path.join(dataset_path, 'train')

    if dataset_path.find('/train') <= 0:
        val_data_path = os.path.join(dataset_path, 'val')
    else:
        val_data_path = ''

    if args_opt.platform == 'GPU':
        train_dataset = create_dataset(dataset_train_path, True, config.rank, config.group_size,
                                       num_parallel_workers=config.work_nums,
                                       batch_size=config.train_batch_size,
                                       image_size=config.image_size)
        if val_data_path != '':
            val_dataset = create_dataset(val_data_path, False, config.rank, 1,
                                         num_parallel_workers=config.work_nums,
                                         batch_size=config.val_batch_size,
                                         image_size=config.image_size)
    else:
        train_dataset = create_dataset(dataset_train_path, True, config.rank, config.group_size,
                                       num_parallel_workers=config.work_nums,
                                       batch_size=config.train_batch_size,
                                       drop_remainder=False, shuffle=True,
                                       cutout=config.cutout, cutout_length=config.cutout_length,
                                       image_size=config.image_size)
        if val_data_path != '':
            val_dataset = create_dataset(val_data_path, False, config.rank, 1,
                                         drop_remainder=False, shuffle=False,
                                         num_parallel_workers=config.work_nums,
                                         batch_size=config.val_batch_size,
                                         image_size=config.image_size)

    batches_per_epoch = train_dataset.get_dataset_size()
    # network
    net_with_loss = NASNetAMobileWithLoss(config)
    if resume != '':
        ckpt = load_checkpoint(resume)
        load_param_into_net(net_with_loss, ckpt)
        print(resume, ' is loaded')

    # learning rate schedule
    lr = get_lr(lr_init=config.lr_init, lr_decay_rate=config.lr_decay_rate,
                num_epoch_per_decay=config.num_epoch_per_decay, total_epochs=config.epoch_size,
                steps_per_epoch=batches_per_epoch, is_stair=True)
    if resume:
        name_dir = os.path.basename(resume)
        name, ext = name_dir.split(".")
        split_result = name.split("_")
        split_2 = split_result[-2].split("-")
        resume_epoch = int(split_2[-1])
        step_num_in_epoch = int(split_result[-1])
        assert step_num_in_epoch == train_dataset.get_dataset_size()\
        , "This script only supports resuming at the end of epoch"
        lr = lr[step_num_in_epoch * resume_epoch:]
        # adjust the epoch_size in config so that the source code for model.train will be simplified.
        config.epoch_size = config.epoch_size - resume_epoch
    lr = Tensor(lr, mstype.float32)

    # optimizer
    decayed_params = []
    no_decayed_params = []
    for param in net_with_loss.trainable_params():
        if 'beta' not in param.name and 'gamma' not in param.name and 'bias' not in param.name:
            decayed_params.append(param)
        else:
            no_decayed_params.append(param)
    group_params = [{'params': decayed_params, 'weight_decay': config.weight_decay},
                    {'params': no_decayed_params},
                    {'order_params': net_with_loss.trainable_params()}]
    optimizer = RMSProp(group_params, lr, decay=config.rmsprop_decay, weight_decay=config.weight_decay,
                        momentum=config.momentum, epsilon=config.opt_eps, loss_scale=config.loss_scale)

    # high performance
    net_with_loss.set_train()
    model = Model(net_with_loss, optimizer=optimizer)

    if val_data_path != '':
        eval_net = NASNetAMobile(config.num_classes, False)
        loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True,
                                                reduction='mean')
        eval_model = mindspore.Model(eval_net, loss, optimizer=None, metrics={'acc'})
        eval_net.set_train(False)

        eval_cb = EvalCallBack(net_with_loss, model, eval_net, eval_model, val_dataset, 1,
                               batches_per_epoch,
                               args_opt.is_modelarts,
                               args_opt.is_distributed,
                               config)

    print("============== Starting Training ==============")
    loss_cb = LossMonitor(per_print_times=batches_per_epoch)
    time_cb = TimeMonitor(data_size=batches_per_epoch)

    if val_data_path != '':
        callbacks = [eval_cb, loss_cb, time_cb]
    else:
        callbacks = [loss_cb, time_cb]

    config_ck = CheckpointConfig(save_checkpoint_steps=batches_per_epoch, keep_checkpoint_max=config.keep_checkpoint_max)
    save_ckpt_path = os.path.join(config.ckpt_path, 'ckpt_' + str(config.rank) + '/')
    ckpoint_cb = ModelCheckpoint(prefix=f"nasnet-a-mobile-rank{config.rank}", directory=save_ckpt_path, config=config_ck)
    if args_opt.is_distributed and config.is_save_on_master == 1:
        if config.rank == 0:
            callbacks.append(ckpoint_cb)
    else:
        callbacks.append(ckpoint_cb)

    model.train(config.epoch_size, train_dataset, callbacks=callbacks, dataset_sink_mode=True)

    if args_opt.is_modelarts:
        moxing.file.copy_parallel(src_url='/cache/train_output', dst_url=args_opt.train_url)

    print("============== Train Success ==================")

    print("data_url   = ", args_opt.data_url)
    print("cutout = " , config.cutout , " cutout_length = " , config.cutout_length)
    print("epoch_size = ", config.epoch_size, " train_batch_size = ", config.train_batch_size,
          " lr_init = ", config.lr_init, " weight_decay = ", config.weight_decay)
    
    if val_data_path != '':
        print("best_acc is ", int(best_acc * 10000) / 10000.0, " on epoch ", 
              best_epoch, " of device ", device_id)

    print("time: ", (time.time() - start_time) / 3600, " hours")
    
    log_filename = os.path.join(save_ckpt_path, 'log_' + str(device_id) + '.txt')
    fp = open(log_filename,'at+')

    print("data_url   = ", args_opt.data_url, file=fp)
    print("cutout = ", config.cutout, " cutout_length = ", config.cutout_length, file=fp)
    print("epoch_size = ", config.epoch_size, " train_batch_size = ", config.train_batch_size,
          " lr_init = ", config.lr_init, " weight_decay = ", config.weight_decay, file=fp)

    if val_data_path != '':
        print("best_acc is ", int(best_acc*10000)/10000.0, " on epoch ", best_epoch,
              " of device ", device_id, file=fp)
    print("time: ", (time.time() - start_time) / 3600, file=fp)
    fp.close()

