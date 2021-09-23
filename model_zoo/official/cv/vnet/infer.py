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
######################## infer VNet example ########################
infer using VNet :
python infer.py
"""

import os
import shutil
import argparse
from src.config import vnet_cfg as cfg
from src.dataset import create_dataset, InferImagelist
from src.vnet import VNet
from src.utils import *
import mindspore.nn as nn
from mindspore import context, Tensor, load_param_into_net, load_checkpoint
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor
from mindspore import Model
from mindspore.nn.metrics import Accuracy
from mindspore.common import set_seed
import numpy as np


parser = argparse.ArgumentParser(description='MindSpore VNet Example')
parser.add_argument('--device_target', type=str, default="Ascend", choices=['Ascend', 'GPU', 'CPU'],
                    help='device where the code will be implemented (default: Ascend)')
parser.add_argument('--dev_id', type=int, default=6, help='choose device id')
args = parser.parse_args()
set_seed(1)

def main():
    """Main entrance for inferring"""
    args = parser.parse_args()
    context.set_context(mode=context.PYNATIVE_MODE, enable_auto_mixed_precision=True,
                        device_target=args.device_target, device_id=args.dev_id)


    dataInferlist = InferImagelist(cfg)
    dataManagerInfer = dataInferlist.dataManagerInfer

    model = VNet()
    model.set_train(False)

    assert cfg['ckpt_path'] is not None, 'No ckpt file!'
    print("=> loading checkpoint '{}'".format(cfg['ckpt_path']))
    params_dict = load_checkpoint(cfg['ckpt_path'])
    load_param_into_net(model, params_dict)

    for i in range(dataInferlist.__len__()):
        img, id= dataInferlist.__getitem__(i)

        output = model(img)
        output = output.asnumpy()
        output = output[0,...]
        print("save predicted label for test '{}'".format(id))
        dataManagerInfer.writeResultsFromNumpyLabel(output, id, '_test', '.mhd', cfg['dirResult'] + '/infer')
    
    evaluation(cfg.dirTrainLabel, cfg['dirResult'] + '/infer')



if __name__ == '__main__':
    main()