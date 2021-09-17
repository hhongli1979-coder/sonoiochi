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
"""
network config setting, will be used in train.py
"""


from easydict import EasyDict as edict

vnet_cfg = edict(
    {
        'task': 'promise12',
        'fold': 0,
        # data setting
        'dirTrainImage': '/root/vnet/promise12/TrainData/img',
        'dirTrainLabel': '/root/vnet/promise12/TrainData/gt',
        'dirTestImage': '',
        'dirTestLabel': '',
        'dirInferImage': '/root/vnet/promise12/TestData',
        'dirResult': 'results/infer',
        'dirPredictionImage': 'results/prediction',
        'ckpt_path': "/root/vnet/results/infer/vnet.promise12.20210914_1418/ckpt/checkpoint_vnet-300_10.ckpt",
        'split_train_list': '/root/vnet/5_fold/0_train.csv',
        'split_test_list': '/root/vnet/5_fold/0_val.csv',
        'normDir': False,
        'dstRes': [1, 1, 1.5],
        'VolSize': [128, 128, 64],
        # training setting
        'batch_size': 4,
        'epochs': 300,
        'lr': 0.001,
        'weight_decay': 1e-4,
        'momentum': 0.99,
        'warmup_step': 120,
        'warmup_ratio': 0.3,
    }
)
