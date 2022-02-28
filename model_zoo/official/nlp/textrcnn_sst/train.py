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
#################train textrcnn example on sst########################
python train.py
"""
import gc
from time import time
import math
import argparse

import mindspore.nn as nn
from mindspore import context
from mindspore.nn.metrics import Accuracy
from mindspore.train.model import Model
from mindspore.train.callback import LossMonitor, ModelCheckpoint, CheckpointConfig, Callback
from mindspore.common import set_seed
from src.dataset import SST5
from src.textrcnn import TextRCNN
from src.config import ModelConfig, TrainConfig

set_seed(1)

class PerformanceCallback(Callback):
    """
    Training performance callback.
    Args:
        batch_size (int): Batch number for one step.
    """

    def __init__(self):
        super(PerformanceCallback, self).__init__()
        self.time = time
        self.last_step = 0

    def step_begin(self, run_context):
        """
        Step begin.
        """
        self.step_begin_time = self.time()

    def step_end(self, run_context):
        """
        Step end.
        """
        params = run_context.original_args()
        cost_time = self.time() - self.step_begin_time
        train_steps = params.batch_num

        inter_train_steps = params.cur_step_num - self.last_step
        print(
            f'epoch {params.cur_epoch_num} step cost time(ms) = {cost_time * 1000 / inter_train_steps} ms, '
            f'train step num: {train_steps}')

        self.last_step = run_context.original_args().cur_step_num

def run_once(args, instance, train_config, model_config):
    """
    Train textrcnn model on dataset once
    """
    train_dataset, dev_dataset, test_dataset = instance.get_dataset(batch_size=train_config.batch_size, epoch_size=1)

    step_size = train_dataset.get_dataset_size()
    print("The step size: ", step_size)
    num_steps = train_config.epoch_size * step_size
    learning_rate = []
    warm_up = [train_config.lr_normal * (i + 1) / math.floor(num_steps * train_config.warmup_range) for i in
               range(math.floor(num_steps * train_config.warmup_range))]
    normal_run = [train_config.lr_normal for _ in range(math.floor(num_steps * train_config.normalrun_range))]
    shrink = [train_config.lr_normal / 20 for _ in range(math.floor(num_steps * train_config.shrink1_range))] \
             + [train_config.lr_normal / 100 for _ in range(math.floor(num_steps * train_config.shrink2_range))]
    learning_rate = learning_rate + warm_up + normal_run + shrink
    loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")

    net = TextRCNN(model_config)
    opt = nn.Adam(filter(lambda x: x.requires_grad, net.get_parameters()), learning_rate=learning_rate,
                  weight_decay=train_config.weight_decay)
    model = Model(net, loss_fn=loss, optimizer=opt, metrics={'acc': Accuracy()})
    loss_cb = LossMonitor()
    print("The vocab size: ", instance.get_dict_size())

    config_ck = CheckpointConfig(save_checkpoint_steps=int(step_size),
                                 keep_checkpoint_max=train_config.keep_checkpoint_max)
    ckpt_cb = ModelCheckpoint(prefix="test", directory=args.train_path, config=config_ck)

    start = time()
    model.train(train_config.epoch_size, train_dataset, callbacks=[loss_cb, PerformanceCallback(), ckpt_cb],
                dataset_sink_mode=True)
    print("total time cost for model: %f s" % (time() - start))
    acc0 = model.eval(train_dataset)
    print("Accuracy of train dataset: {}".format(acc0['acc']))
    acc1 = model.eval(dev_dataset)
    print("Accuracy of dev dataset: {}".format(acc1['acc']))
    acc2 = model.eval(test_dataset)
    print("Accuracy of test dataset: {}".format(acc2['acc']))
    for x in locals().keys():
        del locals()[x]
    gc.collect()


def train_textrcnn(args):
    """
    Train textrcnn model on dataset
    """
    train_config = TrainConfig()
    context.set_context(
        mode=context.GRAPH_MODE,
        device_target=train_config.device_target
        )
    instance = SST5(root_dir=train_config.data_path, max_length=train_config.seq_length,
                    word2vector_path=train_config.glove_path, embed_pretrained=True)
    instance.get_data_info()
    model_config = ModelConfig(vocab_size=instance.get_dict_size(), batch_size=train_config.batch_size,
                               seq_length=train_config.seq_length, embed_table=instance.get_embed_table())

    run_once(args, instance, train_config, model_config)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='MindSpore Textrcnn training script')
    parser.add_argument('--train_path', required=False, default="./models", help='Location of training outputs.')
    arg = parser.parse_args()
    train_textrcnn(arg)
