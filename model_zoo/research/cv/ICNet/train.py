import os
import time
import sys
sys.path.append('/root/bigpingping')
import datetime
import logging
import yaml
from mindspore import Model, context, set_seed
from mindspore.communication.management import init, get_group_size, get_rank
from mindspore.train.callback import CheckpointConfig, ModelCheckpoint, LossMonitor, TimeMonitor
from mindspore.train.serialization import load_checkpoint, load_param_into_net
from dataset.cityscapes_mindrecord import create_icnet_dataset

from mindspore.train.loss_scale_manager import DynamicLossScaleManager
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.dataset as ds
from dataset.cityscapes import CityscapesDataset
from models.icnet import ICNet
from models.icnet_dc import ICNetdc
from utils.lr_scheduler import poly_lr
from mindspore.context import ParallelMode
from mindspore.communication import init
device_id = int(os.getenv('RANK_ID'))
device_num = int(os.getenv('RANK_SIZE'))

context.set_context(mode=context.GRAPH_MODE, device_target='Ascend')




def train_net(data_dir):
    # net = ICNet()
    set_seed(1)
    if device_num > 1:
        context.set_auto_parallel_context(device_num=device_num,
                                          parallel_mode=ParallelMode.DATA_PARALLEL,
                                          parameter_broadcast=True,
                                          gradients_mean=True)
        init()
    # expand_dims = ops.ExpandDims()
    # dataset = CityscapesDataset(data_dir, mode="train")
    # train_ds = ds.GeneratorDataset(dataset, ["imgs", "masks"], shuffle=True, num_shards=device_num, shard_id=device_id)
    prefix = 'cityscapes.mindrecord'
    mindrecord_dir = cfg['train']["mindrecord_dir"]
    mindrecord_file = os.path.join(mindrecord_dir, prefix + '2975')
    dataset = create_icnet_dataset(mindrecord_file, batch_size=4, device_num=device_num, rank_id=device_id)
    print("done")

    train_data_size = dataset.get_dataset_size()
    print("data_size", train_data_size)
    epoch = 160
    network = ICNetdc()  # __init__

    # pretrained_ckpt ='/root/bigpingping/ckpt3/ICNet-100_106.ckpt'
    # param_dict = load_checkpoint(pretrained_ckpt)
    # load_param_into_net(network, param_dict)

    iters_per_epoch = train_data_size
    total_train_steps = iters_per_epoch * epoch
    base_lr = 0.02
    iter_lr = poly_lr(base_lr, total_train_steps, total_train_steps, end_lr=0.0, power=0.9)
    optim = nn.SGD(params=network.trainable_params(), learning_rate=iter_lr, momentum=0.9, weight_decay=0.0001)

    # loss_scale_manager = DynamicLossScaleManager()
    model = Model(network, optimizer=optim, metrics=None)

    config_ck_train = CheckpointConfig(save_checkpoint_steps=iters_per_epoch * 5, keep_checkpoint_max=10)
    ckpoint_cb_train = ModelCheckpoint(prefix='ICNet', directory='/root/bigpingping/ckpt'+str(device_id), config=config_ck_train)
    time_cb_train = TimeMonitor(data_size=dataset.get_dataset_size())
    loss_cb_train = LossMonitor()
    print("train begins------------------------------")
    model.train(epoch=epoch, train_dataset=dataset, callbacks=[ckpoint_cb_train, loss_cb_train, time_cb_train], dataset_sink_mode=True)

if __name__ == '__main__':
    # Set config file
    config_path = "/root/bigpingping/configs/icnet.yaml"
    with open(config_path, "r") as yaml_file:
        cfg = yaml.load(yaml_file.read())
        #print(cfg)
        #print(cfg["model"]["backbone"])
        #print(cfg["train"]["specific_gpu_num"])
    logging.basicConfig(level=logging.INFO)
    train_net(data_dir=cfg['train']["cityscapes_root"])


