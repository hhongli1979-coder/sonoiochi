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

import mindspore.nn as nn
from src.dataset import OmniglotDataset
from src.IterDatasetGenerator import IterDatasetGenerator

def init_lr_scheduler(opt):
    '''
    Initialize the learning rate scheduler
    '''
    milestone = opt.lr_decay_epochs
    lr = [0.0005, 0.00025, 0.000125]
    lr_epoch = nn.piecewise_constant_lr(milestone, lr)
    return lr_epoch

def init_dataset(mode):
    dataset = OmniglotDataset(mode=mode,
                              root='/home/qb/mindspore---prototypical-networks-for-few-shot-learning/dataset')

    return dataset

def init_dataloader(opt, mode):
    dataset = init_dataset(mode)
    if 'train' in mode:
        classes_per_it = opt.classes_per_it_tr
        num_samples = opt.num_support_tr + opt.num_query_tr

    else:
        classes_per_it = opt.classes_per_it_val
        num_samples = opt.num_support_val + opt.num_query_val

    dataloader = IterDatasetGenerator(dataset, classes_per_it, num_samples, opt.iterations)
    return dataloader
