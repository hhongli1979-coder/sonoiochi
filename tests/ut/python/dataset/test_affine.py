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
Testing Affine op in DE
"""
import mindspore.dataset.vision.c_transforms as c_vision
from mindspore import log as logger

GENERATE_GOLDEN = False

DATA_DIR = ["../data/dataset/test_tf_file_3_images/train-0000-of-0001.data"]
SCHEMA_DIR = "../data/dataset/test_tf_file_3_images/datasetSchema.json"
MNIST_DATA_DIR = "../data/dataset/testMnistData"


def test_affine_exception_negative_degrees():
    """
    Feature: Test Affine(input degree in negative)
    Description: Input degree in negative
    Expectation: Got an exception to raise ValueError
    """
    logger.info("test_affine_exception_negative_degrees")
    try:
        _ = c_vision.Affine(degrees=-15)
    except ValueError as e:
        logger.info("Got an exception in DE: {}".format(str(e)))
        assert str(e) == "Input degrees is not within the required interval of [0, 16777216]."


def test_affine_exception_scale_value():
    """
    Feature: Test Affine(scale is not valid)
    Description: Input scale is not valid
    Expectation: Got an exception to raise ValueError
    """
    logger.info("test_affine_exception_scale_value")
    try:
        _ = c_vision.Affine(degrees=15, scale=0.0)
    except ValueError as e:
        logger.info("Got an exception in DE: {}".format(str(e)))
        assert str(e) == "Input scale must be greater than 0."

    try:
        _ = c_vision.Affine(degrees=15, scale=-0.2)
    except ValueError as e:
        logger.info("Got an exception in DE: {}".format(str(e)))
        assert str(e) == "Input scale must be greater than 0."


def test_affine_exception_shear_value():
    """
    Feature: Test Affine(shear is a number but is not positive)
    Description: Input shear is a number but is not positive
    Expectation: Got an exception to raise ValueError
    """
    logger.info("test_affine_exception_shear_value")
    try:
        _ = c_vision.Affine(degrees=15, shear=-5)
    except ValueError as e:
        logger.info("Got an exception in DE: {}".format(str(e)))
        assert str(e) == "Input shear must be greater than 0."


def test_affine_exception_translation_size():
    """
    Feature: Test Affine(translation is not list or a tuple of length 2)
    Description: Input translation is not list or a tuple of length 2
    Expectation: Got an exception to raise TypeError
    """
    logger.info("test_affine_exception_translation_size")
    try:
        _ = c_vision.Affine(degrees=15, translation=(0.1))
    except TypeError as e:
        logger.info("Got an exception in DE: {}".format(str(e)))
        assert str(e) == "Argument translation with value 0.1 is not of type [<class 'list'>," \
                  " <class 'tuple'>], but got <class 'float'>."


if __name__ == "__main__":
    test_affine_exception_negative_degrees()
    test_affine_exception_scale_value()
    test_affine_exception_shear_value()
    test_affine_exception_translation_size()
