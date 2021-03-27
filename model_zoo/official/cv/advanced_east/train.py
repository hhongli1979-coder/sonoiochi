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
"""
#################train advanced_east on dataset########################
"""
import argparse
import datetime
import os
import time

from mindspore import context, Model
from mindspore.communication.management import init, get_rank, get_group_size
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor
from mindspore.context import ParallelMode
from mindspore.train.serialization import load_param_into_net, load_checkpoint
from mindspore.common import set_seed

from src.logging import get_logger
from src.dataset import load_adEAST_dataset, transImage2Mind
from src.model import get_AdvancedEast_net
from src.config import config as cfg
from src.preprocess import preprocess
from src.label import process_label

set_seed(1)


def parse_args():
    """parameters"""
    parser = argparse.ArgumentParser('mindspore classification training')
    parser.add_argument('--device_target', type=str, default='GPU', choices=['Ascend', 'GPU'],
                        help='device where the code will be implemented. (Default: Ascend)')
    parser.add_argument('--device_id', type=int, default=2, help='device id of GPU or Ascend. (Default: None)')

    # network related
    parser.add_argument('--pre_trained', default=False, type=bool, help='model_path, local pretrained model to load')
    parser.add_argument('--epoch_init', default=0, type=int, help='initial epoch number in training')

    # logging and checkpoint related
    parser.add_argument('--ckpt_path', type=str, default='outputs/', help='checkpoint save location')
    parser.add_argument('--ckpt_interval', type=int, default=5, help='ckpt_interval')
    parser.add_argument('--is_save_on_master', type=int, default=1, help='save ckpt on master or all rank')

    # distributed related
    parser.add_argument('--is_distributed', type=int, default=0, help='if multi device')
    parser.add_argument('--rank', type=int, default=0, help='local rank of distributed')
    parser.add_argument('--group_size', type=int, default=1, help='world size of distributed')
    args_opt = parser.parse_args()

    args_opt.initial_epoch = cfg.initial_epoch
    args_opt.epoch_num = cfg.epoch_num
    args_opt.learning_rate = cfg.learning_rate
    args_opt.decay = cfg.decay
    args_opt.batch_size = cfg.batch_size
    args_opt.total_train_img = cfg.total_img * (1-cfg.validation_split_ratio)
    args_opt.total_valid_img = cfg.total_img * cfg.validation_split_ratio
    args_opt.ckpt_save_max = cfg.ckpt_save_max
    args_opt.data_dir = cfg.data_dir
    args_opt.mindsrecord_train_file = cfg.mindsrecord_train_file
    args_opt.mindsrecord_test_file = cfg.mindsrecord_test_file
    args_opt.train_image_dir_name = cfg.train_image_dir_name
    args_opt.train_label_dir_name = cfg.train_label_dir_name
    args_opt.results_dir = cfg.results_dir
    args_opt.last_model_name = cfg.last_model_name
    args_opt.saved_model_file_path = cfg.saved_model_file_path
    args_opt.ds_sink_mode = cfg.ds_sink_mode
    args_opt.amp_level = cfg.amp_level

    return args_opt


if __name__ == '__main__':
    args = parse_args()

    device_num = int(os.environ.get("DEVICE_NUM", 1))
    context.set_context(mode=context.GRAPH_MODE)
    if args.is_distributed:
        if args.device_target == "Ascend":
            context.set_context(device_id=args.device_id, device_target=args.device_target)
            init()
        elif args.device_target == "GPU":
            context.set_context(device_target=args.device_target)
            init()
        args.rank = get_rank()
        args.group_size = get_group_size()
        device_num = args.group_size
        context.reset_auto_parallel_context()
        context.set_auto_parallel_context(device_num=device_num, parallel_mode=ParallelMode.DATA_PARALLEL,
                                          gradients_mean=True)
    else:
        context.set_context(device_id=args.device_id)

    # logger
    args.outputs_dir = os.path.join(args.ckpt_path,
                                    datetime.datetime.now().strftime('%Y-%m-%d_time_%H_%M_%S'))
    args.logger = get_logger(args.outputs_dir, args.rank)


    # create data

    if not os.path.exists(os.path.join(args.data_dir, args.train_image_dir_name)):
        print('{} doesn\'t exist'.format(os.path.join(args.data_dir, args.train_image_dir_name)))
        preprocess()
        process_label()
    if not os.path.exists(os.path.join(args.data_dir, args.mindsrecord_train_file)):
        print('{} doesn\'t exist'.format(os.path.join(args.data_dir, args.mindsrecord_train_file)))
        transImage2Mind(os.path.join(cfg.data_dir, cfg.mindsrecord_train_file))
    if not os.path.exists(os.path.join(args.data_dir, args.mindsrecord_test_file)):
        print('{} doesn\'t exist'.format(os.path.join(args.data_dir, args.mindsrecord_test_file)))
        transImage2Mind(os.path.join(cfg.data_dir, cfg.mindsrecord_test_file), is_val=True)

    # dataset

    train_dataset, batch_num = load_adEAST_dataset(os.path.join(args.data_dir, args.mindsrecord_train_file),
                                                   batch_size=args.batch_size, device_num=device_num,
                                                   rank_id=args.rank, is_training=True, num_parallel_workers=device_num)
    valid_dataset, valid_batch_num = load_adEAST_dataset(os.path.join(args.data_dir, args.mindsrecord_test_file),
                                                         batch_size=args.batch_size, device_num=device_num,
                                                         rank_id=args.rank, is_training=False,
                                                         num_parallel_workers=device_num)

    args.logger.save_args(args)

    # network
    args.logger.important_info('start create network')

    # select for master rank save ckpt or all rank save, compatible for model parallel
    args.rank_save_ckpt_flag = 0
    if args.is_save_on_master:
        if args.rank == 0:
            args.rank_save_ckpt_flag = 1
    else:
        args.rank_save_ckpt_flag = 1

    # get network and init
    loss_net, train_net = get_AdvancedEast_net()

    # pre_trained
    if args.pre_trained:
        load_param_into_net(train_net, load_checkpoint(os.path.join(args.saved_model_file_path,
                                                                    args.last_model_name)))

    # define callbacks
    time_cb = TimeMonitor(data_size=batch_num)
    loss_cb = LossMonitor(per_print_times=batch_num)
    callbacks = []
    ckpt_config = CheckpointConfig(save_checkpoint_steps=args.ckpt_interval * batch_num,
                                   keep_checkpoint_max=args.ckpt_save_max)
    save_ckpt_path = args.saved_model_file_path
    ckpt_cb = ModelCheckpoint(config=ckpt_config,
                              directory=save_ckpt_path,
                              prefix='{}'.format(args.rank))


    model = Model(train_net)
    start = time.time()
    if args.is_distributed & args.is_save_on_master:
        if args.rank == 0:
            callbacks.extend([time_cb, loss_cb])
            callbacks.append(ckpt_cb)
        model.train(args.epoch_num, train_dataset=train_dataset,
                    callbacks=callbacks, dataset_sink_mode=args.ds_sink_mode)
    else:
        callbacks.extend([time_cb, loss_cb])
        callbacks.append(ckpt_cb)
        model.train(args.epoch_num, train_dataset=train_dataset,
                    callbacks=callbacks, dataset_sink_mode=args.ds_sink_mode)
    print('\n\n\n\nTotal time is {:.4f}'.format(time.time() - start))
