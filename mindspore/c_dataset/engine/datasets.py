# Copyright 2019 Huawei Technologies Co., Ltd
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
# ==============================================================================
"""
datasets.py supports various formats of datasets, including ImageNet, TFData,
MNIST, Cifar10/100, Manifest, MindRecord, etc. This module could load data in
high performance and parse data precisely. It also provides the following
operations for users to preprocess data: shuffle, batch, repeat, map, and zip.
"""

import mindspore._c_dataengine as cde
from .iterators import DictIterator

class Dataset():
    def __init__(self):
        self.cpp_dataset = None

    def batch(self, batch_size, drop_remainder = False):
        return BatchDataset(self, batch_size, drop_remainder)

    def repeat(self, count = None):
        return RepeatDataset(self, count)

    def map(self, operations=None, input_columns=None, output_columns=None):
        return MapDataset(self, operations, input_columns, output_columns)

    def shuffle(self, shuffle_size):
        return ShuffleDataset(self, shuffle_size)

    def create_dict_iterator(self):
        return DictIterator(self)

class SourceDataset(Dataset):
    pass

class ImageFolderDataset(SourceDataset):
    def __init__(self, dataset_dir, decode=False, sampler=None, extensions=None, class_indexing=None):
        super().__init__()
        if sampler is not None:
            sampler = sampler.get_internal_sampler()
        self.cpp_dataset = cde.Dataset.ImageFolder(dataset_dir, decode, sampler, extensions, class_indexing)

class MnistDataset(SourceDataset):
    def __init__(self, dataset_dir, sampler=None):
        super().__init__()
        if sampler is not None:
            sampler = sampler.get_internal_sampler()
        self.cpp_dataset = cde.Dataset.Mnist(dataset_dir, sampler)

class Cifar10Dataset(SourceDataset):
    def __init__(self, dataset_dir, num_samples, sampler=None):
        super().__init__()
        if sampler is not None:
            sampler = sampler.get_internal_sampler()
        self.cpp_dataset = cde.Dataset.Cifar10(dataset_dir, num_samples, sampler)

class BatchDataset(Dataset):
    def __init__(self, input_dataset, batch_size, drop_remainder=False):
        super().__init__()
        self.cpp_dataset = input_dataset.cpp_dataset.Batch(batch_size, drop_remainder)

class RepeatDataset(Dataset):
    def __init__(self, input_dataset, count):
        super().__init__()
        if count is None:
            count = -1
        self.cpp_dataset = input_dataset.cpp_dataset.Repeat(count)

class MapDataset(Dataset):
    def __init__(self, input_dataset, operations=None, input_columns=None, output_columns=None):
        super().__init__()
        if operations is not None and not isinstance(operations, list):
            operations = [operations]
        self.cpp_dataset = input_dataset.cpp_dataset.Map(operations, input_columns, output_columns)

class ShuffleDataset(Dataset):
    def __init__(self, input_dataset, shuffle_size):
        super().__init__()
        self.cpp_dataset = input_dataset.cpp_dataset.Shuffle(shuffle_size)
