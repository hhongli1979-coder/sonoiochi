"""
train squeezenet example on imagenet
python train.py
python train.py --data_url ../storage/TempImagenet/tiny_imagenet --train_url ./checkpoint
"""
import mindspore.nn as nn
from mindspore import context
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, Callback
from mindspore.train import Model
from mindspore.nn.metrics import Top1CategoricalAccuracy, Top5CategoricalAccuracy
from mindspore.nn import SoftmaxCrossEntropyWithLogits

from config import imagenetCfg
from dataset import GetImageNetDataset
# from networks import resnet50
from networks import ResidualNet

import argparse

parser = argparse.ArgumentParser(description='ResNet50 train.')
parser.add_argument('--data_url', required=True, default=None, help='Location of data.')
parser.add_argument('--train_url', required=True, default=None, help='Location of training outputs.')
args_opt, unknown = parser.parse_known_args()

imagenetCfg['data_path'] = args_opt.data_url
imagenetCfg['save_path'] = args_opt.train_url


class EvalCallBack(Callback):
    def __init__(self, model, eval_dataset):
        self.model = model
        self.eval_dataset = eval_dataset

    def epoch_end(self, run_context):
        acc = self.model.eval(self.eval_dataset, dataset_sink_mode=False)
        print(acc)


def lr_step():
    dynamic_lr = []
    lr = imagenetCfg['lr']
    max_iter = imagenetCfg['max_iter']

    for i in range(max_iter):
        dynamic_lr.append(lr * (1 - i / max_iter))

    return dynamic_lr


if __name__ == '__main__':
    context.set_context(mode=context.GRAPH_MODE, device_target='Ascend')  # GPU / Ascend  PYNATIVE_MODE / GRAPH_MODE
    sink_mode = True

    # define the loss function
    net_loss = SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')

    # create the network
    att_type = imagenetCfg['att-type']
    network = ResidualNet('ImageNet', 50, 1000, att_type)
    # network = resnet50(class_num=200, att_type=att_type)

    # get the datasets
    data_path = imagenetCfg['data_path']
    ds_train = GetImageNetDataset(data_path + '/train', training=True)
    ds_eval = GetImageNetDataset(data_path + '/val', training=False)

    # define the optimizer
    dynamic_lr = lr_step()
    momentum = imagenetCfg['momentum']
    weight_decay = imagenetCfg['weight_decay']
    net_opt = nn.SGD(network.trainable_params(), dynamic_lr, momentum, weight_decay=weight_decay)

    # save the network model and parameters
    save_checkpoint_steps = imagenetCfg['save_checkpoint_steps']
    keep_checkpoint_max = imagenetCfg['keep_checkpoint_max']
    config_ck = CheckpointConfig(save_checkpoint_steps=save_checkpoint_steps,
                                 keep_checkpoint_max=keep_checkpoint_max)
    ckpoint_cb = ModelCheckpoint(prefix=imagenetCfg['model_name'], directory=imagenetCfg['save_path'], config=config_ck)

    # group layers into an object with training and evaluation features
    model = Model(network, net_loss, net_opt,
                  metrics={"AccuracyTop1": Top1CategoricalAccuracy(), "AccuracyTop5": Top5CategoricalAccuracy()})

    print("============== Starting Training ==============")
    epoch = imagenetCfg['epoch']
    model.train(epoch, ds_train, callbacks=[ckpoint_cb, LossMonitor(), EvalCallBack(model, ds_eval)],
                dataset_sink_mode=sink_mode)
