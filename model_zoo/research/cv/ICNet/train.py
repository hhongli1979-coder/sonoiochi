"""train ICNet and get checkpoint files."""
import os
import sys
import logging
import yaml
import mindspore.nn as nn
from mindspore import Model
from mindspore import context
from mindspore import set_seed
from mindspore.context import ParallelMode
from mindspore.communication import init
from mindspore.train.callback import CheckpointConfig
from mindspore.train.callback import ModelCheckpoint
from mindspore.train.callback import LossMonitor
from mindspore.train.callback import TimeMonitor

device_id = int(os.getenv('RANK_ID'))
device_num = int(os.getenv('RANK_SIZE'))

context.set_context(mode=context.GRAPH_MODE, device_target='Ascend')


def train_net(data_dir):
    """train"""
    set_seed(1234)
    if device_num > 1:
        context.set_auto_parallel_context(device_num=device_num,
                                          parallel_mode=ParallelMode.DATA_PARALLEL,
                                          parameter_broadcast=True,
                                          gradients_mean=True)
        init()
    prefix = 'cityscapes.mindrecord'
    mindrecord_dir = cfg['train']["mindrecord_dir"]
    mindrecord_file = os.path.join(mindrecord_dir, prefix + '2975')
    dataset = create_icnet_dataset(mindrecord_file, batch_size=4, device_num=device_num, rank_id=device_id)
    print("done")

    train_data_size = dataset.get_dataset_size()
    print("data_size", train_data_size)
    epoch = 160
    network = ICNetdc()  # __init__

    iters_per_epoch = train_data_size
    total_train_steps = iters_per_epoch * epoch
    base_lr = 0.02
    iter_lr = poly_lr(base_lr, total_train_steps, total_train_steps, end_lr=0.0, power=0.9)
    optim = nn.SGD(params=network.trainable_params(), learning_rate=iter_lr, momentum=0.9, weight_decay=0.0001)

    # loss_scale_manager = DynamicLossScaleManager()
    model = Model(network, optimizer=optim, metrics=None)

    config_ck_train = CheckpointConfig(save_checkpoint_steps=iters_per_epoch * 5, keep_checkpoint_max=10)
    ckpoint_cb_train = ModelCheckpoint(prefix='ICNet960', directory='/root/bigpingping/ckpt' + str(device_id),
                                       config=config_ck_train)
    time_cb_train = TimeMonitor(data_size=dataset.get_dataset_size())
    loss_cb_train = LossMonitor()
    print("train begins------------------------------")
    model.train(epoch=epoch, train_dataset=dataset, callbacks=[ckpoint_cb_train, loss_cb_train, time_cb_train],
                dataset_sink_mode=True)


if __name__ == '__main__':
    # Set config file
    sys.path.append('/root/bigpingping')
    from dataset.cityscapes_mindrecord import create_icnet_dataset
    from models.icnet_dc import ICNetdc
    from utils.lr_scheduler import poly_lr
    config_path = "/root/bigpingping/configs/icnet.yaml"
    with open(config_path, "r") as yaml_file:
        cfg = yaml.load(yaml_file.read())
    logging.basicConfig(level=logging.INFO)
    train_net(data_dir=cfg['train']["cityscapes_root"])
