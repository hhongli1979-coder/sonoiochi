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
# ==============================================================================
import numpy as np
import pytest

import mindspore.dataset as ds
import mindspore.dataset.transforms.c_transforms as C
import mindspore.dataset.transforms.py_transforms as trans
import mindspore.dataset.vision.py_transforms as F
from mindspore import log as logger


def test_concat_14():
    """
    Test concat: create dataset with different dataset folder, and do diffrent operation then concat
    """
    logger.info("test_concat_14")
    DATA_DIR = "../data/dataset/testPK/data"
    DATA_DIR2 = "../data/dataset/testImageNetData/train/"

    data1 = ds.ImageFolderDataset(DATA_DIR, num_samples=3)
    data2 = ds.ImageFolderDataset(DATA_DIR2, num_samples=2)

    transforms1 = trans.Compose([F.Decode(),
                                 F.Resize((224, 224)),
                                 F.ToTensor()])

    data1 = data1.map(operations=transforms1, input_columns=["image"])
    data2 = data2.map(operations=transforms1, input_columns=["image"])
    data3 = data1 + data2

    # expected, output = [], []
    # for d in data1.create_tuple_iterator(num_epochs=1, output_numpy=True):
    #     expected.append(d[0])
    # for d in data2.create_tuple_iterator(num_epochs=1, output_numpy=True):
    #     expected.append(d[0])
    # for d in data3.create_tuple_iterator(num_epochs=1, output_numpy=True):
    #     output.append(d[0])
    #
    # assert len(expected) == len(output)
    # np.array_equal(np.array(output), np.array(expected))

    assert sum([1 for _ in data3]) == 5
    # assert data3.get_dataset_size() == 5

if __name__ == "__main__":
    test_concat_14()
