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
Testing Example.
"""
import cv2
import numpy as np
from PIL import Image
import pytest

import mindspore.dataset as ds
import mindspore.dataset.vision as vision
from mindspore.dataset.vision import Border, ConvertMode

IMAGE_DIR = "../data/dataset/testPK/data"
CIFAR10_DIR = "../data/dataset/testCifar10Data"


def test_example_param_a():
    """
    Feature: Example
    Description: Test parameter param_a
    Expectation: Output image shape is as expected
    """
    dataset = ds.ImageFolderDataset(IMAGE_DIR, num_samples=10)
    transforms = [vision.Decode(to_pil=False),
                  vision.Example(0, 10.0, "linear")]
    dataset = dataset.map(operations=transforms, input_columns=["image"])
    for data in dataset.create_dict_iterator(num_epochs=1):
        assert data["image"].shape == (2268, 4032, 3)

    dataset = ds.ImageFolderDataset(IMAGE_DIR, num_samples=10)
    transforms = [vision.Decode(to_pil=True),
                  vision.Example(255, 10.0, "linear")]
    dataset = dataset.map(operations=transforms, input_columns=["image"])
    for data in dataset.create_dict_iterator(num_epochs=1):
        assert data["image"].shape == (2268, 4032, 3)


def test_example_param_b():
    """
    Feature: Example
    Description: Test parameter param_b
    Expectation: Output image shape is as expected
    """
    dataset = ds.Cifar10Dataset(CIFAR10_DIR, num_samples=10, shuffle=False)
    transforms = [vision.Example(255, 0.0, "linear")]
    dataset = dataset.map(operations=transforms, input_columns=["image"])
    for data in dataset.create_dict_iterator(num_epochs=1):
        assert data["image"].shape == (32, 32, 3)

    dataset = ds.Cifar10Dataset(CIFAR10_DIR, num_samples=10, shuffle=False)
    transforms = [vision.Example(255, 49.9, "linear")]
    dataset = dataset.map(operations=transforms, input_columns=["image"])
    for data in dataset.create_dict_iterator(num_epochs=1):
        assert data["image"].shape == (32, 32, 3)


def test_example_param_c():
    """
    Feature: Example
    Description: Test parameter param_c
    Expectation: Output image shape is as expected
    """
    dataset = ds.Cifar10Dataset(CIFAR10_DIR, num_samples=10, shuffle=False)
    transforms = [vision.Example(255, 0.0, "linear")]
    dataset = dataset.map(operations=transforms, input_columns=["image"])
    for data in dataset.create_dict_iterator(num_epochs=1):
        assert data["image"].shape == (32, 32, 3)

    dataset = ds.Cifar10Dataset(CIFAR10_DIR, num_samples=10, shuffle=False)
    transforms = [vision.Example(255, 0.0, "cubic")]
    dataset = dataset.map(operations=transforms, input_columns=["image"])
    for data in dataset.create_dict_iterator(num_epochs=1):
        assert data["image"].shape == (32, 32, 3)


def test_example_param_d():
    """
    Feature: Example
    Description: Test parameter param_d
    Expectation: Output image shape is as expected
    """
    dataset = ds.Cifar10Dataset(CIFAR10_DIR, num_samples=10, shuffle=False)
    transforms = [vision.Example(255, 0.0, "linear", [0, 0])]
    dataset = dataset.map(operations=transforms, input_columns=["image"])
    for data in dataset.create_dict_iterator(num_epochs=1):
        assert data["image"].shape == (32, 32, 3)

    dataset = ds.Cifar10Dataset(CIFAR10_DIR, num_samples=10, shuffle=False)
    transforms = [vision.Example(255, 0.0, "linear", (0, 0))]
    dataset = dataset.map(operations=transforms, input_columns=["image"])
    for data in dataset.create_dict_iterator(num_epochs=1):
        assert data["image"].shape == (32, 32, 3)

    dataset = ds.Cifar10Dataset(CIFAR10_DIR, num_samples=10, shuffle=False)
    transforms = [vision.Example(255, 0.0, "linear", (256, 512))]
    dataset = dataset.map(operations=transforms, input_columns=["image"])
    for data in dataset.create_dict_iterator(num_epochs=1):
        assert data["image"].shape == (32, 32, 3)


def test_example_eager(show=False):
    """
    Feature: Example
    Description: Test eager mode
    Expectation: Output image shape is as expected
    """
    img = cv2.imread("../data/dataset/apple.jpg")
    img = vision.Example(255, 0.0, "linear", (256, 512))(img)
    assert img.shape == (2268, 4032, 3)

    img = Image.open("../data/dataset/apple.jpg").convert("RGB")
    img = vision.Example(0, 49.9, "linear", (0, 0))(img)
    assert img.shape == (2268, 4032, 3)
    if show:
        Image.fromarray(img).show()


def test_example_grayscale():
    """
    Feature: Example
    Description: Test on grayscale image
    Expectation: Output image shape is as expected
    """
    dataset = ds.Cifar10Dataset(CIFAR10_DIR, num_samples=10, shuffle=False)
    transforms = [vision.ConvertColor(ConvertMode.COLOR_RGB2GRAY),
                  vision.Example(255, 0.0, "linear", (256, 512))]
    dataset = dataset.map(operations=transforms, input_columns=["image"])
    for data in dataset.create_dict_iterator(num_epochs=1):
        assert data["image"].shape == (32, 32)


def test_example_precision():
    """
    Feature: Example
    Description: Test the result precision
    Expectation: Results of Example are as expected
    """
    np.random.seed(0)
    img = np.random.randint(0, 255, (50, 50), dtype=np.uint8)
    img = vision.Example(100, 25.0, "linear", (10, 5))(img)
    expected = img  # Todo: expected result to compare with
    np.testing.assert_array_equal(img, expected)


def test_example_check():
    """
    Feature: Example
    Description: Test parameter check
    Expectation: Errors and logs are as expected
    """

    def test_invalid_input(error, error_msg, param_a=128, param_b=25.0, param_c="linear", param_d=(0, 0),
                           data=np.random.randint(0, 255, (28, 28, 3), dtype=np.uint8)):
        with pytest.raises(error) as error_info:
            _ = vision.Example(param_a, param_b, param_c, param_d)(data)
        assert error_msg in str(error_info.value)

    # validate param_a
    test_invalid_input(TypeError, "is not of type", param_a=3.5)
    test_invalid_input(ValueError, "is not within the required interval", param_a=-1)
    test_invalid_input(ValueError, "is not within the required interval", param_a=256)

    # validate param_b
    test_invalid_input(TypeError, "is not of type", param_b="5")
    test_invalid_input(ValueError, "is not within the required interval", param_b=-0.1)
    test_invalid_input(ValueError, "is not within the required interval", param_b=51)

    # validate param_c
    test_invalid_input(TypeError, "is not of type", param_c=12)
    test_invalid_input(ValueError, "param_c should be a valid interpolation, but got empty string", param_c="")

    # validate param_d
    test_invalid_input(TypeError, "is not of type", param_d="[]")
    test_invalid_input(TypeError, "param_d should be of length 2", param_d=[])
    test_invalid_input(TypeError, "param_d should be of length 2", param_d=[1])
    test_invalid_input(TypeError, "is not of type", param_d=[1, "2"])

    # validate data
    test_invalid_input(RuntimeError, "the channel of image tensor does not match the requirement of operator",
                       data=np.random.randint(0, 255, (28, 28, 4), dtype=np.uint8))
    test_invalid_input(RuntimeError, "the dimension of image tensor does not match the requirement of operator",
                       data=np.random.randint(0, 255, 28, dtype=np.uint8))
    test_invalid_input(RuntimeError, "the data type of image tensor does not match the requirement of operator",
                       data=np.random.randint(0, 255, (28, 28, 3), dtype=np.int32))


if __name__ == "__main__":
    test_example_param_a()
    test_example_param_b()
    test_example_param_c()
    test_example_param_d()
    test_example_eager()
    test_example_grayscale()
    test_example_precision()
    test_example_check()
