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
'''create dataset and dataloader'''
import logging
import os
import mindspore
import mindspore.dataset as de
from mindspore.communication.management import init, get_rank, get_group_size

def _get_rank_info():
    """Get rank size and rank id."""
    rank_size = int(os.environ.get('RANK_SIZE', 1))
    if rank_size > 1:
        rank_size = get_group_size()
        rank_id = get_rank()
    else:
        rank_size = 1
        rank_id = 0

    return rank_size, rank_id


def create_dataset(phase, dataset_opt,gpu_ids,epochs = 1,target = 'GPU'):
    mode = dataset_opt['mode']
    if mode == 'LQGT':
        from src.data.LQGT_dataset import LQGTDataset as D
    else:
        raise NotImplementedError('Dataset [{:s}] is not recognized.'.format(mode))

    if target == 'Ascend':
        rank_size, rank_id = _get_rank_info()

    if phase == "train":
        dataset = D(dataset_opt)
        sampler = None
        num_workers = dataset_opt['n_workers']
        shuffle = True
        num_shards = None if rank_size == 1 else rank_size
        shard_id = None if rank_size == 1 else rank_id
        de_dataset =  de.GeneratorDataset(dataset,["low_quality","ground_truth"],sampler=sampler,
                                    num_parallel_workers=num_workers,shuffle=shuffle,
                                    num_shards=num_shards, shard_id=shard_id,)  

        batch_size = dataset_opt['batch_size']
        de_dataset=de_dataset.batch(batch_size,drop_remainder=True)

        columns_to_project = ["low_quality","ground_truth"]
        de_dataset = de_dataset.project(columns=columns_to_project)
        
        de_dataset = de_dataset.repeat(epochs)

        return de_dataset
    else:
        dataset = D(dataset_opt)
        sampler = None
        num_workers = 1
        shuffle = False
        de_dataset =  de.GeneratorDataset(dataset,["low_quality","ground_truth"],sampler=sampler,
                                    num_parallel_workers=num_workers,shuffle=shuffle) 

        batch_size = 1
        de_dataset=de_dataset.batch(batch_size)

        columns_to_project = ["low_quality","ground_truth"]
        de_dataset = de_dataset.project(columns=columns_to_project)

        return de_dataset






