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
"""
This module provides APIs to load and process various datasets: MNIST,
CIFAR-10, CIFAR-100, VOC, ImageNet, CelebA dataset, etc. It also supports
datasets in special format, including mindrecord, tfrecord, manifest. Users
can also create samplers with this module to sample data.
"""

from .engine.datasets import zip, ImageFolderDataset, ManifestDataset, MnistDataset, Cifar10Dataset, Cifar100Dataset, \
    CelebADataset, CLUEDataset, CSVDataset, MindDataset, RandomDataset, TFRecordDataset, CocoDataset, VOCDataset, \
    Shuffle, Schema, SourceDataset
from .engine.iterators import DictIterator
from .engine.samplers import DistributedSampler, PKSampler, RandomSampler, SequentialSampler, SubsetRandomSampler, \
    WeightedRandomSampler, Sampler

__all__ = ["zip", "ImageFolderDataset", "ManifestDataset", "MnistDataset", "CelebADataset", "Cifar10Dataset",
           "Cifar100Dataset", "CLUEDataset", "CSVDataset", "RandomDataset", "TFRecordDataset", "CocoDataset",
           "VOCDataset", "DictIterator", "MindDataset",
           "DistributedSampler", "PKSampler", "RandomSampler", "SequentialSampler", "SubsetRandomSampler",
           "WeightedRandomSampler", "Schema", "SourceDataset"]
