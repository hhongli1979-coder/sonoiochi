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
Introduction of MindRecord.

MindRecord module provides data reading, writing, searching and converting for MindSpore format dataset.
Users could generate mindRecord files by `FileWriter` API and use
`MindDataset API <https://www.mindspore.cn/docs/en/master/api_python/dataset/mindspore.dataset.MindDataset.html>`_
to read them.

.. image:: data_conversion_concept_en.png

Users could convert any dataset to mindrecord format through the following methods, refer to
`Converting Dataset to MindRecord <https://www.mindspore.cn/docs/en/master/model_train/dataset/record.html>`_ .

Users could also configure encryption, decryption, and integrity check to ensure the security of MindRecord datasets.
"""

from .filewriter import FileWriter
from .filereader import FileReader
from .mindpage import MindPage
from .common.exceptions import *
from .shardutils import SUCCESS, FAILED
from .tools.cifar10_to_mr import Cifar10ToMR
from .tools.cifar100_to_mr import Cifar100ToMR
from .tools.csv_to_mr import CsvToMR
from .tools.imagenet_to_mr import ImageNetToMR
from .tools.mnist_to_mr import MnistToMR
from .tools.tfrecord_to_mr import TFRecordToMR
from .config import *

__all__ = ['FileWriter', 'FileReader', 'MindPage',
           'Cifar10ToMR', 'Cifar100ToMR', 'CsvToMR', 'ImageNetToMR', 'MnistToMR', 'TFRecordToMR',
           'set_enc_key', 'set_enc_mode', 'set_dec_mode',
           'SUCCESS', 'FAILED']
