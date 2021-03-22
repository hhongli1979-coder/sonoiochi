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

import os
# os.environ['GLOG_v'] = '3'
from src.parser_util import get_parser
from src.protonet import ProtoNet
from src.metric import PrototyAccLoss
from src.EvalCallBack import EvalCallBack
from src.PrototypicalLoss import PrototypicalLoss
import mindspore.nn as nn
from mindspore.train import Model
from mindspore.train.callback import LossMonitor, TimeMonitor, CheckpointConfig, ModelCheckpoint
from mindspore import dataset as ds
import mindspore.context as context
from model_init import init_dataloader

def train(opt, tr_dataloader, net, loss_fn, optim, val_dataloader=None):

    inp = ds.GeneratorDataset(tr_dataloader, column_names=['data', 'label'])
    model = Model(net, loss_fn, optimizer=optim, metrics={"PrototyAccLoss": PrototyAccLoss()})

    eval_data = ds.GeneratorDataset(val_dataloader, column_names=['data', 'label'])
    eval_cb = EvalCallBack(model, eval_data, opt.experiment_root)
    config = CheckpointConfig(save_checkpoint_steps=10,
                              keep_checkpoint_max=5,
                              saved_network=net)
    ckpoint_cb = ModelCheckpoint(prefix='protonet', directory='checkpoints', config=config)

    print('==========training test==========')
    model.train(opt.epochs, inp, callbacks=[TimeMonitor(), eval_cb, ckpoint_cb, LossMonitor()])

def main():
    options = get_parser().parse_args()
    if not os.path.exists(options.experiment_root):
        os.makedirs(options.experiment_root)
    # mox.file.copy_parallel(src_url=options.data_url, dst_url='/cache/dataset')
    tr_dataloader = init_dataloader(options, 'train')
    val_dataloader = init_dataloader(options, 'val')
    loss_fn = PrototypicalLoss(options.num_support_tr)
    Net = ProtoNet()
    optim = nn.Adam(params=Net.trainable_params(), learning_rate=0.0005)

    train(options, tr_dataloader, Net, loss_fn, optim, val_dataloader)

if __name__ == '__main__':
    context.set_context(device_id=7)
    context.set_context(mode=context.GRAPH_MODE)
    main()
