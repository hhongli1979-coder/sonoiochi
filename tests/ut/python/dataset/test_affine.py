# Copyright 2022 Huawei Technologies Co., Ltd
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
Testing Affine op in DE
"""
import cv2
import numpy as np
from numpy.testing import assert_allclose
import PIL

import mindspore.dataset as ds
import mindspore.dataset.transforms.transforms
import mindspore.dataset.vision as vision
from mindspore.dataset.vision import Inter
from mindspore import log as logger
from util import visualize_list

GENERATE_GOLDEN = False

DATA_DIR = ["../data/dataset/test_tf_file_3_images/train-0000-of-0001.data"]
SCHEMA_DIR = "../data/dataset/test_tf_file_3_images/datasetSchema.json"
MNIST_DATA_DIR = "../data/dataset/testMnistData"


def generate_numpy_random_rgb(shape):
    """
    Only generate floating points that are fractions like n / 256, since they
    are RGB pixels. Some low-precision floating point types in this test can't
    handle arbitrary precision floating points well.
    """
    return np.random.randint(0, 256, shape) / 255.


def test_affine_exception_degrees_type():
    """
    Feature: Test Affine degrees type
    Description: Input the type of degrees is list
    Expectation: Got an exception to raise TyoeError
    """
    logger.info("test_affine_exception_degrees_type")
    try:
        _ = vision.Affine(degrees=[15.0], translate=[-1, 1], scale=1.0, shear=[1, 1])
    except TypeError as e:
        logger.info("Got an exception in DE: {}".format(str(e)))
        assert str(e) == "Argument degrees with value [15.0] is not of type [<class 'int'>, <class 'float'>], " \
                         "but got <class 'list'>."


def test_affine_exception_scale_value():
    """
    Feature: Test Affine(scale is not valid)
    Description: Input scale is not valid
    Expectation: Got an exception to raise ValueError
    """
    logger.info("test_affine_exception_scale_value")
    try:
        _ = vision.Affine(degrees=15, translate=[1, 1], scale=0.0, shear=10)
    except ValueError as e:
        logger.info("Got an exception in DE: {}".format(str(e)))
        assert str(e) == "Input scale must be greater than 0."

    try:
        _ = vision.Affine(degrees=15, translate=[1, 1], scale=-0.2, shear=10)
    except ValueError as e:
        logger.info("Got an exception in DE: {}".format(str(e)))
        assert str(e) == "Input scale must be greater than 0."


def test_affine_exception_shear_size():
    """
    Feature: Test Affine(shear is not list or a tuple of length 2)
    Description: Input shear is not list or a tuple of length 2
    Expectation: Got an exception to raise TypeError
    """
    logger.info("test_affine_shear_size")
    try:
        _ = vision.Affine(degrees=15, translate=[1, 1], scale=1.5, shear=[1.5, 3.5, 3.5])
    except TypeError as e:
        logger.info("Got an exception in DE: {}".format(str(e)))
        assert str(e) == "Shear should be a sequence containing two values."


def test_affine_exception_translate_size():
    """
    Feature: Test Affine(translate is not list or a tuple of length 2)
    Description: Input translate is not list or a tuple of length 2
    Expectation: Got an exception to raise TypeError
    """
    logger.info("test_affine_exception_translate_size")
    try:
        _ = vision.Affine(degrees=15, translate=[1, 1, 1], scale=1.9, shear=[10.1])
    except TypeError as e:
        logger.info("Got an exception in DE: {}".format(str(e)))
        assert str(e) == "The length of translate should be 2."


def test_affine_exception_translate_value():
    """
    Feature: Test Affine(translate value)
    Description: Input translate is not a sequence
    Expectation: Got an exception to raise TypeError
    """
    logger.info("test_affine_exception_translate_value")
    try:
        _ = vision.Affine(degrees=15, translate=(0.1,), scale=2.1, shear=[1.5, 1.5])
    except TypeError as e:
        logger.info("Got an exception in DE: {}".format(str(e)))
        assert str(e) == "The length of translate should be 2."


def test_affine_op():
    """
    Feature: Affine op
    Description: Test Affine in Python transformations
    Expectation: The dataset is processed as expected
    """
    # First dataset
    transforms1 = [vision.Decode(True), vision.Resize([64, 64]), vision.ToTensor()]
    transforms1 = mindspore.dataset.transforms.transforms.Compose(
        transforms1)
    ds1 = ds.TFRecordDataset(DATA_DIR,
                             SCHEMA_DIR,
                             columns_list=["image"],
                             shuffle=False)
    ds1 = ds1.map(operations=transforms1, input_columns=["image"])

    # Second dataset
    transforms2 = [
        vision.Decode(True),
        vision.Resize([64, 64]),
        vision.Affine(degrees=15, translate=[0.2, 0.2], scale=1.1, shear=[10.0, 10.0]),
        vision.ToTensor()
    ]
    transform2 = mindspore.dataset.transforms.transforms.Compose(
        transforms2)
    ds2 = ds.TFRecordDataset(DATA_DIR,
                             SCHEMA_DIR,
                             columns_list=["image"],
                             shuffle=False)
    ds2 = ds2.map(operations=transform2, input_columns=["image"])

    num_iter = 0
    image_affine = []
    image_original = []
    for data1, data2 in zip(ds1.create_dict_iterator(num_epochs=1),
                            ds2.create_dict_iterator(num_epochs=1)):
        num_iter += 1
        ori_img = (data1["image"].transpose(1, 2, 0) * 255).asnumpy()
        cvt_img = (data2["image"].transpose(1, 2, 0) * 255).asnumpy()
        image_affine.append(cvt_img)
        image_original.append(ori_img)
    visualize_list(image_original, image_affine)

def test_affine_eager():
    """
    Feature: Affine op
    Description: Test eager support for Affine Cpp implementation
    Expectation: Receive non-None output image from op
    """
    # Eager 3-channel
    rgb_flat = generate_numpy_random_rgb((64, 3)).astype(np.float32)
    img_in = rgb_flat.reshape((8, 8, 3))

    affine_op = vision.Affine(degrees=1.0, translate=[-1, 0], scale=0.9, shear=[3.5, 3.5], resample=Inter.BILINEAR)
    img_out = affine_op(img_in)
    assert img_out is not None

    img_in2 = PIL.Image.open("../data/dataset/apple.jpg").convert("RGB")

    affine_op2 = vision.Affine(degrees=1.0, translate=[0, 1], scale=0.9, shear=[3.5, 3.5], resample=Inter.BILINEAR)
    img_out2 = affine_op2(img_in2)
    assert img_out2 is not None


if __name__ == "__main__":
    test_affine_exception_degrees_type()
    test_affine_exception_scale_value()
    test_affine_exception_shear_size()
    test_affine_exception_translate_size()
    test_affine_exception_translate_value()
    test_affine_pipeline()
    test_affine_eager()
