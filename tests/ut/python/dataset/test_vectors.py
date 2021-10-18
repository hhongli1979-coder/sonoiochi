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

import numpy as np

import mindspore.dataset as ds
import mindspore.dataset.text as text

DATA_PATH = "../data/dataset/testVectors/"


def test_vectors_with_dim_different():
    """
    Feature: Vectors
    Description: test with some vectors have the same number of dimensions
    Expectation: throw correct error and message
    """
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        vector = text.Vectors(DATA_PATH + "words_dim_different.txt", unknown_init=myUnk, max_vectors=myMaxVectors)
        testString = ['The', '.', 'THAT', 'of', 'am']
        testRes = vector.lookup(testString, "True")
        testRes.asnumpy()
    except RuntimeError as e:
        assert "Not all vectors have the same number of dimensions." in str(e)


def test_vectors_with_empty_words():
    """
    Feature: Vectors
    Description: test with the count of `unknown_init`'s element is different with word vector
    Expectation: throw correct error and message
    """
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        vector = text.Vectors(DATA_PATH + "words_empty.txt", unknown_init=myUnk, max_vectors=myMaxVectors)
        testString = ['The', '.', 'THAT', 'of', 'am']
        testRes = vector.lookup(testString, "True")
        testRes.asnumpy()
    except RuntimeError as e:
        assert "Unexpected error. The count of `unknown_init`'s element is different with word vector." in str(e)


def test_vectors_from_file():
    """
    Feature: Vectors
    Description: test with only one parameter
    Expectation: return correct tensor
    """
    vector = text.Vectors(DATA_PATH + "vectors.txt", unknown_init=None, max_vectors=None)
    testString = ['the', '.', 'that', 'of', 'am']
    res = Tensor([[0.418, 0.24968, -0.41242, 0.1217, 0.34527],
                  [0.15164, 0.30177, -0.16763, 0.17684, 0.31719],
                  [0.88387, -0.14199, 0.13566, 0.098682, 0.51218],
                  [0.70853, 0.57088, -0.4716, 0.18048, 0.54449],
                  [0, 0, 0, 0, 0]])
    testRes = vector.lookup(testString)
    testRes_array = testRes.asnumpy()
    res_array = res.asnumpy()
    assert np.array_equal(res_array, testRes_array)


def test_vectors_from_file_myMaxVectors():
    """
    Feature: Vectors
    Description: test with all parameters
    Expectation: return correct tensor
    """
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = 5
    vector = text.Vectors(DATA_PATH + "vectors.txt", unknown_init=myUnk, max_vectors=myMaxVectors)
    testString = ['the', '.', 'that', 'of', 'am']
    res = Tensor([[0.418, 0.24968, -0.41242, 0.1217, 0.34527],
                  [0.15164, 0.30177, -0.16763, 0.17684, 0.31719],
                  [-1, -1, -1, -1, -1],
                  [0.70853, 0.57088, -0.4716, 0.18048, 0.54449],
                  [-1, -1, -1, -1, -1]])
    testRes = vector.lookup(testString)
    testRes_array = testRes.asnumpy()
    res_array = res.asnumpy()
    assert np.array_equal(res_array, testRes_array)


def test_vectors_from_file_myUnk():
    """
    Feature: Vectors
    Description: test with two parameters
    Expectation: return correct tensor
    """
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    vector = text.Vectors(DATA_PATH + "vectors.txt", unknown_init=myUnk, max_vectors=None)
    testString = ['the', '.', 'that', 'of', 'am']
    res = Tensor([[0.418, 0.24968, -0.41242, 0.1217, 0.34527],
                  [0.15164, 0.30177, -0.16763, 0.17684, 0.31719],
                  [0.88387, -0.14199, 0.13566, 0.098682, 0.51218],
                  [0.70853, 0.57088, -0.4716, 0.18048, 0.54449],
                  [-1, -1, -1, -1, -1]])
    testRes = vector.lookup(testString)
    testRes_array = testRes.asnumpy()
    res_array = res.asnumpy()
    assert np.array_equal(res_array, testRes_array)


def test_vectors_from_file_with_info():
    """
    Feature: Vectors
    Description: test with file have info
    Expectation: return correct tensor
    """
    vector = text.Vectors(DATA_PATH + "words_with_info.txt", unknown_init=None, max_vectors=None)
    testString = ['the', '.', 'that', 'of', 'am']
    res = Tensor([[0.418, 0.24968, -0.41242, 0.1217, 0.34527, -0.04445718411],
                  [0.15164, 0.30177, -0.16763, 0.17684, 0.31719, 0.33973],
                  [0, 0, 0, 0, 0, 0],
                  [0.70853, 0.57088, -0.4716, 0.18048, 0.54449, 0.72603],
                  [0, 0, 0, 0, 0, 0]])
    testRes = vector.lookup(testString)
    testRes_array = testRes.asnumpy()
    res_array = res.asnumpy()
    assert np.array_equal(res_array, testRes_array)


def test_vectors_from_not_exist_file():
    """
    Feature: Vectors
    Description: test with file not exist
    Expectation: throw correct error and message
    """
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        text.Vectors(DATA_PATH + "not_exist.txt", unknown_init=myUnk, max_vectors=myMaxVectors)
    except FileNotFoundError as e:
        assert str(e) == "Sorry, the file does not exist."


def test_vectors_lookup_lowercase():
    """
    Feature: Vectors
    Description: test with tokens and lower_case_backup=True
    Expectation: return correct tensor
    """
    vector = text.Vectors(DATA_PATH + "vectors.txt", unknown_init=None, max_vectors=None)
    testString = ['The', '.', 'THAT', 'of', 'am']
    res = Tensor([[0.418, 0.24968, -0.41242, 0.1217, 0.34527],
                  [0.15164, 0.30177, -0.16763, 0.17684, 0.31719],
                  [0.88387, -0.14199, 0.13566, 0.098682, 0.51218],
                  [0.70853, 0.57088, -0.4716, 0.18048, 0.54449],
                  [0, 0, 0, 0, 0]])
    testRes = vector.lookup(testString, lower_case_backup=True)
    testRes_array = testRes.asnumpy()
    res_array = res.asnumpy()
    assert np.array_equal(res_array, testRes_array)


def test_vectors_with_string():
    """
    Feature: Vectors
    Description: test with one string and lower_case_backup=True
    Expectation: return correct tensor
    """
    vector = text.Vectors(DATA_PATH + "vectors.txt", unknown_init=None, max_vectors=None)
    res = Tensor([0.418, 0.24968, -0.41242, 0.1217, 0.34527])
    testRes = vector.lookup("The", True)
    testRes_array = testRes.asnumpy()
    res_array = res.asnumpy()
    assert np.array_equal(res_array, testRes_array)


def test_vectors_with_wrong_info():
    """
    Feature: Vectors
    Description: test with the token is 1-dimensional
    Expectation: throw correct error and message
    """
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        vector = text.Vectors(DATA_PATH + "words_with_wrong_info.txt", unknown_init=myUnk, max_vectors=myMaxVectors)
        testString = ['The', '.', 'THAT', 'of', 'am']
        testRes = vector.lookup(testString, "True")
        testRes.asnumpy()
    except RuntimeError as e:
        assert "Unexpected error. The token is 1-dimensional." in str(e)


def test_vectors_with_wrong_max_vectors():
    """
    Feature: Vectors
    Description: test with max_vectors less than 0
    Expectation: throw correct error and message
    """
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = -1
    try:
        text.Vectors(DATA_PATH + "vectors.txt", unknown_init=myUnk, max_vectors=myMaxVectors)
    except ValueError as e:
        assert str(e) == "Input max_vectors must be greater than 0."


def test_vectors_with_wrong_type1():
    """
    Feature: Vectors
    Description: test with max_vectors type is float
    Expectation: throw correct error and message
    """
    myUnk = Tensor(np.array([-1, -1, -1, -1]))
    myMaxVectors = 1.0
    try:
        text.Vectors(DATA_PATH + "vectors.txt", unknown_init=myUnk, max_vectors=myMaxVectors)
    except TypeError as e:
        assert str(e) == "Argument max_vectors with value 1.0 is not of type [<class 'int'>], but got <class 'float'>."


def test_vectors_with_wrong_type2():
    """
    Feature: Vectors
    Description: test with max_vectors type is str
    Expectation: throw correct error and message
    """
    myUnk = Tensor(np.array([-1, -1, -1, -1]))
    myMaxVectors = "1"
    try:
        text.Vectors(DATA_PATH + "vectors.txt", unknown_init=myUnk, max_vectors=myMaxVectors)
    except TypeError as e:
        assert str(e) == "Argument max_vectors with value 1 is not of type [<class 'int'>], but got <class 'str'>."


def test_vectors_with_wrong_type3():
    """
    Feature: Vectors
    Description: test with one token type is str
    Expectation: throw correct error and message
    """
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        vector = text.Vectors(DATA_PATH + "vectors.txt", unknown_init=myUnk, max_vectors=myMaxVectors)
        testString = ['the', '.', 'that', 'of', 'am', 1.000]
        testRes = vector.lookup(testString)
        testRes.asnumpy()
    except TypeError as e:
        assert str(e) == "Argument tokens[5] with value 1.0 is not of type [<class 'str'>], but got <class 'float'>."


def test_vectors_with_wrong_type4():
    """
    Feature: Vectors
    Description: test with testString type is str
    Expectation: throw correct error and message
    """
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        vector = text.Vectors(DATA_PATH + "vectors.txt", unknown_init=myUnk, max_vectors=myMaxVectors)
        testString = 1.000
        testRes = vector.lookup(testString)
        testRes.asnumpy()
    except TypeError as e:
        assert str(e) == "Argument tokens with value 1.0 is not of type [<class 'str'>], but got <class 'float'>."


def test_vectors_with_wrong_type5():
    """
    Feature: Vectors
    Description: test with value True type is str
    Expectation: throw correct error and message
    """
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        vector = text.Vectors(DATA_PATH + "vectors.txt", unknown_init=myUnk, max_vectors=myMaxVectors)
        testString = ['The', '.', 'THAT', 'of', 'am']
        testRes = vector.lookup(testString, "True")
        testRes.asnumpy()
    except TypeError as e:
        s = "Argument lower_case_backup with value True is not of type [<class 'bool'>], but got <class 'str'>."
        assert str(e) == s


def test_vectors_with_wrong_type6():
    """
    Feature: Vectors
    Description: test with unknown_init type is numpy.ndarray
    Expectation: throw correct error and message
    """
    myUnk = np.array([-1, -1, -1, -1])
    myMaxVectors = 1.0
    try:
        text.Vectors(DATA_PATH + "vectors.txt", unknown_init=myUnk, max_vectors=myMaxVectors)
    except TypeError as e:
        s = "Argument unknown_init with value [-1 -1 -1 -1] "\
            "is not of type [<class 'mindspore.common.tensor.Tensor'>], but got <class 'numpy.ndarray'>."
        assert str(e) == s


def test_vectors_with_wrong_unknowninit():
    """
    Feature: Vectors
    Description: test with the count of `unknown_init`s element is different with word vector
    Expectation: throw correct error and message
    """
    myUnk = Tensor(np.array([-1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        text.Vectors(DATA_PATH + "vectors.txt", unknown_init=myUnk, max_vectors=myMaxVectors)
    except TypeError as e:
        assert str(e) == "The count of `unknown_init`s element is different with word vector."

def test_vectors_from_file_new():
    """
    Feature: Vectors
    Description: test with only one parameter
    Expectation: return correct tensor
    """
    vectors = text.Vectors.from_file(DATA_PATH + "vectors.txt")
    to_vectors = text.ToVectors(vectors)
    data = ds.TextFileDataset(DATA_FILE, shuffle=False)
    data = data.map(operations=to_vectors, input_columns=["text"])
    ind = 0
    res = [[0.418, 0.24968, -0.41242, 0.1217, 0.34527, -0.04445718411],
           [0, 0, 0, 0, 0, 0],
           [0.15164, 0.30177, -0.16763, 0.17684, 0.31719, 0.33973],
           [0.70853, 0.57088, -0.4716, 0.18048, 0.54449, 0.72603],
           [0.68047, -0.039263, 0.30186, -0.17792, 0.42962, 0.032246],
           [0.26818, 0.14346, -0.27877, 0.016257, 0.11384, 0.69923],
           [0, 0, 0, 0, 0, 0]]
    for d in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        test_res = (d["text"]).asnumpy()
        assert np.array_equal(np.array(res[ind]), test_res), ind
        ind += 1


if __name__ == '__main__':
    # test_vectors_with_dim_different()
    # test_vectors_with_empty_words()
    # test_vectors_from_file()
    # test_vectors_from_file_myMaxVectors()
    # test_vectors_from_file_myUnk()
    # test_vectors_from_file_with_info()
    # test_vectors_from_not_exist_file()
    # test_vectors_lookup_lowercase()
    # test_vectors_with_string()
    # test_vectors_with_wrong_info()
    # test_vectors_with_wrong_max_vectors()
    # test_vectors_with_wrong_type1()
    # test_vectors_with_wrong_type2()
    # test_vectors_with_wrong_type3()
    # test_vectors_with_wrong_type4()
    # test_vectors_with_wrong_type5()
    # test_vectors_with_wrong_type6()
    # test_vectors_with_wrong_unknowninit()
    test_vectors_from_file_new()
