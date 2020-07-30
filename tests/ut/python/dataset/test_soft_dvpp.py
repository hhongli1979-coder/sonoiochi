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
"""
Testing soft dvpp SoftDvppDecodeReiszeJpeg and SoftDvppDecoeRandomCropResizeJpeg in DE
"""
import mindspore.dataset as ds
import mindspore.dataset.transforms.vision.c_transforms as vision
from mindspore import log as logger

IMG_DIR = "../data/dataset/testSoftDvpp/data"


def test_soft_dvpp_decode_resize_jpeg():
    """
    Test SoftDvppDecodeResizeJpeg op
    """
    logger.info("test_decode_op")

    data1 = ds.ImageFolderDatasetV2(IMG_DIR)
    # 4032, 2268
    data1 = data1.map(input_columns=["image"], operations=[vision.SoftDvppDecodeResizeJpeg(4032, 1134)],
                      num_parallel_workers=1)

    for item1 in data1.create_dict_iterator():
        actual = item1["image"]
        assert actual.shape == (1134, 4032, 3)


def test_soft_dvpp_random_crop_decode_resize_jpeg():
    """
    Test SoftDvppDecoeRandomCropResizeJpeg op
    """
    logger.info("test_decode_op")

    data1 = ds.ImageFolderDatasetV2(IMG_DIR)
    # 4032, 2268
    data1 = data1.map(input_columns=["image"], operations=[vision.SoftDvppDecodeRandomCropResizeJpeg(2016, 2268)],
                      num_parallel_workers=1)

    for item1 in data1.create_dict_iterator():
        actual = item1["image"]
        assert actual.shape == (2268, 2016, 3)


if __name__ == "__main__":
    test_soft_dvpp_decode_resize_jpeg()
    test_soft_dvpp_random_crop_decode_resize_jpeg()
