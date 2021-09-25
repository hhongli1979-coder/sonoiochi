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
import importlib
import multiprocessing
from .base_data_loader import BaseDataLoader
import mindspore.dataset as de
from .base_dataset import BaseDataset
from .distributed_sampler import DistributedSampler

from mindspore import context
from mindspore.context import ParallelMode
from mindspore.communication.management import get_rank


def find_dataset_using_name(dataset_name):
    dataset_filename = "src.datasets." + dataset_name + "_dataset"
    datasetlib = importlib.import_module(dataset_filename)

    dataset = None
    target_dataset_name = dataset_name.replace('_', '') + 'dataset'
    for name, cls in datasetlib.__dict__.items():
        if name.lower() == target_dataset_name.lower() \
           and issubclass(cls, BaseDataset):
            dataset = cls

    if dataset is None:
        print(
            "In %s.py, there should be a subclass of BaseDataset with class name that matches %s in lowercase."
            % (dataset_filename, target_dataset_name))
        exit(0)

    return dataset


def get_option_setter(dataset_name):
    dataset_class = find_dataset_using_name(dataset_name)
    return dataset_class.modify_commandline_options


def create_dataset(opt):
    dataset = find_dataset_using_name(opt.dataset_mode)
    instance = dataset()
    instance.initialize(opt)
    print("dataset [%s] was created" % (instance.name()))
    return instance


def CreateDataLoader(opt):
    data_loader = CustomDatasetDataLoader(opt)
    return data_loader


class CustomDatasetDataLoader(BaseDataLoader):
    def name(self):
        return 'CustomDatasetDataLoader'

    def __init__(self, opt):
        BaseDataLoader.__init__(self, opt)
        self.dataset = create_dataset(opt)
        device_num = opt.device_num
        rank = 0
        cores = multiprocessing.cpu_count()
        num_parallel_workers = min(2, int(cores / device_num))
        parallel_mode = context.get_auto_parallel_context("parallel_mode")
        if parallel_mode in [
                ParallelMode.DATA_PARALLEL, ParallelMode.HYBRID_PARALLEL,
                ParallelMode.AUTO_PARALLEL
        ]:
            rank = get_rank()
        distributed_sampler = DistributedSampler(len(self.dataset),
                                                 device_num,
                                                 rank,
                                                 shuffle=True)
        self.dataloader = de.GeneratorDataset(
            self.dataset,
            column_names=[
                'A', 'B', 'center', 'eyel_A', 'eyel_B', 'eyer_A', 'eyer_B',
                'nose_A', 'nose_B', 'mouth_A', 'mouth_B', 'hair_A', 'hair_B',
                'bg_A', 'bg_B', 'mask', 'mask2', 'dt1gt', 'dt2gt'
            ],
            sampler=distributed_sampler,
            num_parallel_workers=1)

        self.dataloader = self.dataloader.batch(opt.batch_size,
                                                drop_remainder=True).repeat(1)

        self.dataloader = self.dataloader.create_dict_iterator()

    def load_data(self):
        return self

    def __len__(self):
        return min(len(self.dataset), self.opt.max_dataset_size)

    # def __iter__(self):
    #     for i, data in enumerate(self.dataloader):
    #         if i * self.opt.batch_size >= self.opt.max_dataset_size:
    #             break
    #         yield data
