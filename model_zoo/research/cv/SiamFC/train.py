# Copyright 2021 Huawei Technologies Co., Ltd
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

import sys
import os
import lmdb
import pickle
import argparse
import src
from src.config import config
from src.alexnet import SiameseAlexNet
from src.dataset import ImagnetVIDDataset
from src.custom_transforms import  ToTensor,RandomStretch, \
    RandomCrop, CenterCrop
from mindspore.common import  set_seed
from mindspore.train.loss_scale_manager import DynamicLossScaleManager
from mindspore import context
from mindspore.context import ParallelMode
import mindspore.dataset as ds
from mindspore import nn
from mindspore.train import Model
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor
import mindspore.dataset.transforms.py_transforms as py_transforms
sys.path.append(os.getcwd())
sys.path.append(os.getcwd())


def train(data_dir):
    # loading meta data
    meta_data_path = os.path.join(data_dir, "meta_data.pkl")
    meta_data = pickle.load(open(meta_data_path, 'rb'))  # rb是打开二进制文件，文本文件用r打开
    all_videos = [x[0] for x in meta_data]

    set_seed(1234)
   # train_videos, valid_videos = train_test_split(all_videos, test_size=0.1,train_size=0.9,
   #                                               random_state=config.seed)
    train_videos=all_videos
    random_crop_size = config.instance_size - 2 * config.total_stride  # 255-2*8=239
    train_z_transforms = py_transforms.Compose([
        RandomStretch(),
        CenterCrop((config.exemplar_size, config.exemplar_size)),  # 127
        ToTensor()
    ])
    train_x_transforms =  py_transforms.Compose([
        RandomStretch(),
        RandomCrop((random_crop_size, random_crop_size),
                   config.max_translate),  # (239,239,3)
                    ToTensor()
    ])
    valid_z_transforms = py_transforms.Compose([
        CenterCrop((config.exemplar_size, config.exemplar_size)),  # (127,127)
        ToTensor()
    ])
    valid_x_transforms = py_transforms.Compose([
        ToTensor()
    ])
    db = lmdb.open(data_dir + '.lmdb', readonly=True, map_size=int(50e12))
    # create dataset
    train_dataset = ImagnetVIDDataset(db, train_videos, data_dir,
                                      train_z_transforms, train_x_transforms)
  #  valid_dataset = ImagnetVIDDataset(db, valid_videos, data_dir,
  #                                   valid_z_transforms, valid_x_transforms, training=False)
    dataset= ds.GeneratorDataset(train_dataset,["exemplar_img","instance_img"],shuffle=True)
    dataset=dataset.batch(batch_size=8,drop_remainder=True)
    print(dataset.get_dataset_size())
    # for data in dataset.create_dict_iterator():
    #    print(data)
    # dataset=ds.GeneratorDataset(train_dataset,["exemplar_img", "instance_img"],shuffle=True)
    #validloader_S = valid_dataset.shuffle(buffer_size = valid_dataset.get_dataset_size())
    #validloader_B = validloader_S.batch(batch_size=config.valid_batch_size,drop_remainder=True)
    #validloader = validloader_B.repeat(count=30)
    #if not os.path.exists(config.log_dir):
    #    os.mkdir(config.log_dir)


    #设置网络
    network = SiameseAlexNet(train=True)  # __init__
    #动态学习率共训练60个epoch,第20个epoch将学习率降低*0.1，第40个epoch将学习率降低*0.05
    # lr = _generate_steps_lr(config.lr,6650,config.epoch)
    # lr = Tensor(lr).astype(np.float32)
    learning_rate = 1e-2;
    end_learning_rate =1e-5;
    total_step=config.epoch*config.num_per_epoch;
    step_per_epoch = 53200;
    decay_epoch=config.epoch;
    power =1.0;
    lr=nn.polynomial_decay_lr(learning_rate,end_learning_rate,total_step,step_per_epoch,decay_epoch,power);
    optim = nn.SGD(params=network.trainable_params(),learning_rate=lr,momentum=config.momentum,weight_decay=config.weight_decay)
    #加载优化器

    loss_scale_manager = DynamicLossScaleManager()
    # model = Model(network,loss_scale_manager=loss_scale_manager,optimizer=optim,metrics=None)
    model = Model(network, optimizer=optim, loss_scale_manager=loss_scale_manager,metrics=None,amp_level='O3')
    #设置checkpoint
    config_ck_train = CheckpointConfig(save_checkpoint_steps=6650,keep_checkpoint_max=20)
    ckpoint_cb_train = ModelCheckpoint(prefix ='SiamFC',directory='./models/siamfc_{}.ckpt',config=config_ck_train)
    #训练参数设置
    time_cb_train = TimeMonitor(data_size=config.num_per_epoch)
    loss_cb_train =LossMonitor()
    #train
    model.train(epoch=config.epoch,train_dataset=dataset,callbacks=[time_cb_train, ckpoint_cb_train, loss_cb_train],dataset_sink_mode=False)
    #
    # for i, data in enumerate(dataset.create_tuple_iterator(output_numpy=True)):
    #     print(i)
    #     print(data[0], data[1])
    # acc=model.eval(validloader,dataset_sink_mode=False)
    # print(acc)
    # config_ck_valid = CheckpointConfig(save_checkpoint_seconds=400, keep_checkpoint_max=10)
    # ckpoint_cb_valid = ModelCheckpoint(prefix='SiamFC', directory='./models/siamfc_{}.ckpt', config=config_ck_valid)
    # time_cb_valid = TimeMonitor(data_size=validloader.get_dataset_size())
    # loss_cb_valid = LossMonitor()
    # model.train(epoch=config.epoch, train_dataset=validloader, callbacks=[time_cb_valid,ckpoint_cb_valid, loss_cb_valid])


if __name__ == '__main__':
    # Fire(train) # Command Line Interfaces  生成命令行接口

    # 参数
    parser = argparse.ArgumentParser(description=" SiamFC Train")
    parser.add_argument('--device_target', type=str, default="Ascend", choices=['GPU', 'CPU', 'Ascend'],
                        help='the target device to run, support "GPU", "CPU". Default: "Ascend".')
    parser.add_argument('--data_path', default="/data/VID/ILSVRC_VID_CURATION_train", type=str, help=" the path of data")
    parser.add_argument('--device_id',type=int,default=4,help='device id of GPU or Ascend')
    parser.add_argument('--sink_size',type=int,default=-1,help='control the amount of data in each sink')
    args = parser.parse_args()

    device_num =int(os.environ.get("DEVICE_NUM",1))
    device_target = args.device_target
    if device_target=="Ascend":
        context.set_context(
            mode=context.GRAPH_MODE,
            device_id=5,
            save_graphs=False,
            device_target=args.device_target)
        if  device_num >1:
            context.reset_auto_parallel_context()
            context.set_auto_parallel_context(device_num=device_num,parallel_mode=ParallelMode.DATA_PARALLEL,
                                              gradients_mean = True)
    # 训练
    train(args.data_path)