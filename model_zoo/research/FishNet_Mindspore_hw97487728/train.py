import os
import time
import mindspore.nn as nn
from mindspore import context
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, Callback
from mindspore.train import Model
from mindspore.nn.metrics import Top1CategoricalAccuracy, Top5CategoricalAccuracy

from config import cfg
from utils import count_params
from dataset import GetImageNetDataset
# from networks import fishnet99, fishnet150, fishnet201
from fish_networks import fish99

import argparse

parser = argparse.ArgumentParser(description='ResNet50 train.')
parser.add_argument('--data_url', required=True, default=None, help='Location of data.')
parser.add_argument('--train_url', required=True, default=None, help='Location of training outputs.')
args_opt, unknown = parser.parse_known_args()

cfg['data_path'] = args_opt.data_url
cfg['save_path'] = args_opt.train_url

# cfg['data_path'] = '../storage/TempImagenet/tiny_imagenet'
# cfg['save_path'] = 'checkpoints'

if not os.path.exists(cfg['save_path']):
    os.mkdir(cfg['save_path'])


class EvalCallBack(Callback):
    def __init__(self, model, eval_dataset):
        self.model = model
        self.eval_dataset = eval_dataset

    def epoch_end(self, run_context):
        acc = self.model.eval(self.eval_dataset, dataset_sink_mode=False)
        print(acc)


class Timer(Callback):
    def epoch_begin(self, run_context):
        self.start = time.time()

    def epoch_end(self, run_context):
        cb_params = run_context.original_args()
        print('Time for epoch {} is {} sec'.format(cb_params.cur_epoch_num, time.time() - self.start))



def lr_step():
    dynamic_lr = []
    lr = cfg['lr']
    max_iter = cfg['max_iter']

    for i in range(max_iter):
        dynamic_lr.append(lr * (1 - i / max_iter))

    return dynamic_lr


if __name__ == '__main__':
    context.set_context(mode=context.PYNATIVE_MODE, device_target='Ascend')  # GPU / Ascend  PYNATIVE_MODE / GRAPH_MODE
    sink_mode = False

    model = fish99()
    # count_params(model)

    criterion = nn.SoftmaxCrossEntropyWithLogits(sparse=True)

    optimizer = nn.SGD(model.trainable_params(), lr_step(), momentum=cfg['momentum'], weight_decay=cfg['weight_decay'])

    # get the datasets
    data_path = cfg['data_path']
    ds_train = GetImageNetDataset(data_path + '/train', training=True)
    ds_eval = GetImageNetDataset(data_path + '/val', training=False)

    # save the network model and parameters
    save_checkpoint_steps = cfg['save_checkpoint_steps']
    keep_checkpoint_max = cfg['keep_checkpoint_max']
    config_ck = CheckpointConfig(save_checkpoint_steps=save_checkpoint_steps,
                                 keep_checkpoint_max=keep_checkpoint_max)
    ckpoint_cb = ModelCheckpoint(prefix=cfg['model_name'], directory=cfg['save_path'], config=config_ck)

    # group layers into an object with training and evaluation features
    model = Model(model, criterion, optimizer,
                  metrics={"AccuracyTop1": Top1CategoricalAccuracy(), "AccuracyTop5": Top5CategoricalAccuracy()})

    print("============== Starting Training ==============")
    epoch = cfg['epoch']
    model.train(epoch, ds_train, callbacks=[ckpoint_cb, LossMonitor(), EvalCallBack(model, ds_eval), Timer()],
                dataset_sink_mode=sink_mode)
