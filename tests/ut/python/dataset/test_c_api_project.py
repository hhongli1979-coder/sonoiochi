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
import numpy as np

import mindspore.dataset as ds
import mindspore.dataset.transforms.c_transforms as C
import mindspore.dataset.vision.py_transforms as F
from mindspore.common import dtype as mstype
import numpy as np

DATA_DIR = "../data/dataset/testPK/data"


def load_ImageFolder(path):
    labels, images = [], []
    data1 = ds.ImageFolderDataset(DATA_DIR, shuffle=False)

    # May still get stuck when using np.testing.assert_array_equal() to make comparison after apply map.
    # However, using np.array_equal() is fine.
    # transforms1 = F.ComposeOp([F.Decode(),
    #                            F.Resize((224, 224)),
    #                            F.ToTensor()])

    # data1 = data1.map(input_columns=["image"], operations=transforms1())

    for d in data1.create_tuple_iterator(num_epochs=1, output_numpy=True):
        images.append(d[0])
        labels.append(d[1])
    return data1, images, labels

def get_dataset_size(data):
    num_iter = 0
    for _ in data:
        num_iter+=1
    return num_iter

def test_case_project_single_column():
    column1 = ["label"]
    column2 = ["image"]
    data, images, labels = load_ImageFolder(DATA_DIR)

    i = 0
    for d in data.create_tuple_iterator(num_epochs=1, output_numpy=True):
        np.testing.assert_array_equal(d[0], images[i])
        np.testing.assert_array_equal(d[1], labels[i])
        i += 1

    data1 = data.project(columns=column1)
    i = 0
    for d in data1.create_tuple_iterator(num_epochs=1, output_numpy=True):
        np.testing.assert_array_equal(d[0], labels[i])
        i += 1

    data2 = data.project(columns=column2)
    i = 0
    for d in data2.create_tuple_iterator(num_epochs=1, output_numpy=True):
        np.testing.assert_array_equal(d[0], images[i])
        i += 1

def test_case_project_multiple_columns_in_order():
    columns = ["image", "label"]
    data1, images, labels = load_ImageFolder(DATA_DIR)

    data1 = data1.project(columns=columns)

    i = 0
    for d in data1.create_tuple_iterator(num_epochs=1, output_numpy=True):
        np.testing.assert_array_equal(d[0], images[i])
        np.testing.assert_array_equal(d[1], labels[i])
        i += 1

def test_case_project_multiple_columns_out_of_order():
    columns = ["label", "image"]
    data1, images, labels = load_ImageFolder(DATA_DIR)

    data1 = data1.project(columns=columns)

    i = 0
    for d in data1.create_tuple_iterator(num_epochs=1, output_numpy=True):
        np.testing.assert_array_equal(d[1], images[i])
        np.testing.assert_array_equal(d[0], labels[i])
        i += 1

def test_case_project_map():
    columns = ["label", "image"]
    data1, images, labels = load_ImageFolder(DATA_DIR)

    data1 = data1.project(columns=columns)
    type_cast_op = C.TypeCast(mstype.int64)
    data1 = data1.map(operations=type_cast_op, input_columns=["image"])

    i = 0
    for d in data1.create_tuple_iterator(num_epochs=1, output_numpy=True):
        np.testing.assert_array_equal(d[1], images[i])
        np.testing.assert_array_equal(d[0], labels[i])
        assert (d[0].dtype == "int32")
        assert (d[1].dtype == "int64")
        i += 1

def test_case_map_project():
    columns = ["label", "image"]
    data1, images, labels = load_ImageFolder(DATA_DIR)

    type_cast_op = C.TypeCast(mstype.int64)
    data1 = data1.map(operations=type_cast_op, input_columns=["image"])
    data1 = data1.project(columns=columns)

    i = 0
    for d in data1.create_tuple_iterator(num_epochs=1, output_numpy=True):
        np.testing.assert_array_equal(d[1], images[i])
        np.testing.assert_array_equal(d[0], labels[i])
        assert (d[0].dtype == "int32")
        assert (d[1].dtype == "int64")
        i += 1

def test_case_project_between_maps():
    columns = ["label", "image"]
    data1, images, labels = load_ImageFolder(DATA_DIR)

    type_cast_op = C.TypeCast(mstype.int64)
    data1 = data1.map(operations=type_cast_op, input_columns=["image"])
    data1 = data1.map(operations=type_cast_op, input_columns=["image"])
    data1 = data1.map(operations=type_cast_op, input_columns=["image"])
    data1 = data1.map(operations=type_cast_op, input_columns=["image"])

    data1 = data1.project(columns=columns)

    data1 = data1.map(operations=type_cast_op, input_columns=["image"])
    data1 = data1.map(operations=type_cast_op, input_columns=["image"])
    data1 = data1.map(operations=type_cast_op, input_columns=["image"])
    data1 = data1.map(operations=type_cast_op, input_columns=["image"])

    i = 0
    for d in data1.create_tuple_iterator(num_epochs=1, output_numpy=True):
        np.testing.assert_array_equal(d[1], images[i])
        np.testing.assert_array_equal(d[0], labels[i])
        assert (d[0].dtype == "int32")
        assert (d[1].dtype == "int64")
        i += 1

def test_case_project_repeat():
    columns = ["label", "image"]
    data1, images, labels = load_ImageFolder(DATA_DIR)
    size = get_dataset_size(data1)

    data1 = data1.project(columns=columns)
    repeat_count = 2
    data1 = data1.repeat(repeat_count)

    i = 0
    for d in data1.create_tuple_iterator(num_epochs=1, output_numpy=True):
        if (i >= size):
            np.testing.assert_array_equal(d[1], images[i - size])
            np.testing.assert_array_equal(d[0], labels[i - size])
        else:
            np.testing.assert_array_equal(d[1], images[i])
            np.testing.assert_array_equal(d[0], labels[i])
        i += 1

    assert(i == size*repeat_count)

def test_case_repeat_project():
    columns = ["label", "image"]
    data1, images, labels = load_ImageFolder(DATA_DIR)
    size = get_dataset_size(data1)

    repeat_count = 2
    data1 = data1.repeat(repeat_count)
    data1 = data1.project(columns=columns)

    i = 0
    for d in data1.create_tuple_iterator(num_epochs=1, output_numpy=True):
        if (i >= size):
            np.testing.assert_array_equal(d[1], images[i - size])
            np.testing.assert_array_equal(d[0], labels[i - size])
        else:
            np.testing.assert_array_equal(d[1], images[i])
            np.testing.assert_array_equal(d[0], labels[i])
        i += 1

    assert(i == size*repeat_count)

def test_case_map_project_map_project():
    columns1 = ["label", "image"]
    columns2 = ["image", "label"]
    data1, images, labels = load_ImageFolder(DATA_DIR)

    type_cast_op = C.TypeCast(mstype.int64)
    data1 = data1.map(operations=type_cast_op, input_columns=["image"])
    data1 = data1.project(columns=columns1)
    data1 = data1.map(operations=type_cast_op, input_columns=["label"])
    data1 = data1.project(columns=columns2)

    i = 0
    for d in data1.create_tuple_iterator(num_epochs=1, output_numpy=True):
        np.testing.assert_array_equal(d[0], images[i])
        np.testing.assert_array_equal(d[1], labels[i])
        assert (d[0].dtype == "int64")
        assert (d[1].dtype == "int64")
        i += 1

# SKIP test_column_order because of missing GeneratorDataset()
def skip_test_column_order():
    """test the output dict has maintained an insertion order."""

    def gen_3_cols(num):
        for i in range(num):
            yield (np.array([i * 3]), np.array([i * 3 + 1]), np.array([i * 3 + 2]))

    def test_config(num, col_order):
        dst = ds.GeneratorDataset((lambda: gen_3_cols(num)), ["col1", "col2", "col3"]).batch(batch_size=num)
        dst = dst.project(col_order)
        res = dict()
        for item in dst.create_dict_iterator(num_epochs=1):
            res = item
        return res

    assert list(test_config(1, ["col3", "col2", "col1"]).keys()) == ["col3", "col2", "col1"]
    assert list(test_config(2, ["col1", "col2", "col3"]).keys()) == ["col1", "col2", "col3"]
    assert list(test_config(3, ["col2", "col3", "col1"]).keys()) == ["col2", "col3", "col1"]

if __name__ == '__main__':
    test_case_project_single_column()
    test_case_project_multiple_columns_in_order()
    test_case_project_multiple_columns_out_of_order()
    test_case_project_map()
    test_case_map_project()
    test_case_project_between_maps()
    test_case_project_repeat()
    test_case_repeat_project()
    test_case_map_project_map_project()
    skip_test_column_order()
