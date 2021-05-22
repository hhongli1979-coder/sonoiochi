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
# ==============================================================================
import mindspore.dataset as ds
import mindspore.dataset.vision.c_transforms as vision

DATA_DIR = "/root/mindspore/tests/ut/data/dataset/testKITTI/kitti"
IMAGE_SHAPE = [370, 375, 375, 375, 375, 375, 374, 375, 375]


def test_KITTI_detection():
    data1 = ds.KITTIDataset(
        DATA_DIR, usage="train", shuffle=False, decode=True, num_samples=9)
    num = 0
    count = [0, 0, 0, 0, 0, 0, 0, 0]
    for item in data1.create_dict_iterator(num_epochs=1, output_numpy=True):
        assert item["image"].shape[0] == IMAGE_SHAPE[num]
        for label in item["label"]:
            count[label[0]] += 1
        num += 1
    print(data1.get_class_indexing())
    assert num == 9
    assert count == [18, 2, 23, 1, 2, 0, 0, 1]


def test_case():
    data1 = ds.KITTIDataset(DATA_DIR,
                            usage="train", decode=True, num_samples=9)
    resize_op = vision.Resize((224, 224))
    data1 = data1.map(operations=resize_op, input_columns=["image"])
    repeat_num = 4
    data1 = data1.repeat(repeat_num)
    batch_size = 2
    data1 = data1.batch(batch_size, drop_remainder=True, pad_info={})
    num = 0
    for _ in data1.create_dict_iterator(num_epochs=1):
        num += 1
    assert num == 18


def test_KITTI_exception():

    try:
        data3 = ds.KITTIDataset(DATA_DIR,
                                usage="notexist", decode=True, num_samples=9)
        for _ in data3.create_dict_iterator(num_epochs=1):
            pass
        assert False
    except ValueError:
        pass

    def exception_func(item):
        raise Exception("Error occur!")

    try:
        data = ds.KITTIDataset(DATA_DIR,
                               usage="train", shuffle=False, num_samples=9)
        data = data.map(operations=exception_func, input_columns=[
                        "image"], num_parallel_workers=1)
        for _ in data.__iter__():
            pass
        assert False
    except RuntimeError as e:
        assert "map operation: [PyFunc] failed. The corresponding data files" in str(
            e)

    try:
        data = ds.KITTIDataset(DATA_DIR,
                               usage="train", shuffle=False, num_samples=9)
        data = data.map(operations=vision.Decode(), input_columns=[
                        "image"], num_parallel_workers=1)
        data = data.map(operations=exception_func, input_columns=[
                        "image"], num_parallel_workers=1)
        for _ in data.__iter__():
            pass
        assert False
    except RuntimeError as e:
        assert "map operation: [PyFunc] failed. The corresponding data files" in str(
            e)

    try:
        data = ds.KITTIDataset(DATA_DIR,
                               usage="train", shuffle=False, num_samples=9)
        data = data.map(operations=exception_func, input_columns=[
                        "bbox"], num_parallel_workers=1)
        for _ in data.__iter__():
            pass
        assert False
    except RuntimeError as e:
        assert "map operation: [PyFunc] failed. The corresponding data files" in str(
            e)

    try:
        data = ds.KITTIDataset(DATA_DIR,
                               usage="train", shuffle=False, num_samples=9)
        data = data.map(operations=exception_func, input_columns=[
                        "label"], num_parallel_workers=1)
        for _ in data.__iter__():
            pass
        assert False
    except RuntimeError as e:
        assert "map operation: [PyFunc] failed. The corresponding data files" in str(
            e)

    try:
        data = ds.KITTIDataset(DATA_DIR,
                               usage="train", shuffle=False, num_samples=9)
        data = data.map(operations=exception_func, input_columns=[
                        "alpha"], num_parallel_workers=1)
        for _ in data.__iter__():
            pass
        assert False
    except RuntimeError as e:
        assert "map operation: [PyFunc] failed. The corresponding data files" in str(
            e)

    try:
        data = ds.KITTIDataset(DATA_DIR,
                               usage="train", shuffle=False, num_samples=9)
        data = data.map(operations=exception_func, input_columns=[
                        "dimensions"], num_parallel_workers=1)
        for _ in data.__iter__():
            pass
        assert False
    except RuntimeError as e:
        assert "map operation: [PyFunc] failed. The corresponding data files" in str(
            e)

    try:
        data = ds.KITTIDataset(DATA_DIR,
                               usage="train", shuffle=False, num_samples=9)
        data = data.map(operations=exception_func, input_columns=[
                        "location"], num_parallel_workers=1)
        for _ in data.__iter__():
            pass
        assert False
    except RuntimeError as e:
        assert "map operation: [PyFunc] failed. The corresponding data files" in str(
            e)

    try:
        data = ds.KITTIDataset(DATA_DIR,
                               usage="train", shuffle=False, num_samples=9)
        data = data.map(operations=exception_func, input_columns=[
                        "occuluded"], num_parallel_workers=1)
        for _ in data.__iter__():
            pass
        assert False
    except RuntimeError as e:
        assert "map operation: [PyFunc] failed. The corresponding data files" in str(
            e)

    try:
        data = ds.KITTIDataset(DATA_DIR,
                               usage="train", shuffle=False, num_samples=9)
        data = data.map(operations=exception_func, input_columns=[
                        "rotation_y"], num_parallel_workers=1)
        for _ in data.__iter__():
            pass
        assert False
    except RuntimeError as e:
        assert "map operation: [PyFunc] failed. The corresponding data files" in str(
            e)
    try:
        data = ds.KITTIDataset(DATA_DIR,
                               usage="train", shuffle=False, num_samples=9)
        data = data.map(operations=exception_func, input_columns=[
                        "truncated"], num_parallel_workers=1)
        for _ in data.__iter__():
            pass
        assert False

    except RuntimeError as e:
        assert "map operation: [PyFunc] failed. The corresponding data files" in str(
            e)


def test_KITTI_num_classes():
    data1 = ds.KITTIDataset(DATA_DIR,
                            usage="train", shuffle=False, decode=True)
    assert data1.num_classes() is None

    data2 = ds.KITTIDataset(DATA_DIR,
                            usage="train",  decode=True)
    assert data2.num_classes() is None


if __name__ == '__main__':
    test_KITTI_detection()
    test_case()
    test_KITTI_num_classes()
    test_KITTI_exception()
