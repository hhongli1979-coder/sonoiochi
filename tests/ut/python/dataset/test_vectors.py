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

from mindspore import Tensor
import mindspore.dataset.text as text

PRE_TRAINING_WORD_VECTORS_FILE = "../data/dataset/testVectors/vectors.txt"
PRE_TRAINING_WORD_WITH_INFO_FILE = "../data/dataset/testVectors/words_with_info.txt"
PRE_TRAINING_NOT_EXIST_FILE = "../data/dataset/testVectors/not_exist.txt"
PRE_TRAINING_WORD_WITH_DIFFERENT_DIM_FILE = "../data/dataset/testVectors/words_dim_different.txt"
PRE_TRAINING_WORD_EMPTY_FILE = "../data/dataset/testVectors/words_empty.txt"
PRE_TRAINING_WORD_WITH_WRONG_INFO_FILE = "../data/dataset/testVectors/words_with_wrong_info.txt"

def test_vectors_with_dim_different():
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        vector = text.Vectors(PRE_TRAINING_WORD_WITH_DIFFERENT_DIM_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
        testString = ['The', '.', 'THAT', 'of', 'am']
        testRes = vector.lookup(testString, "True")
        testRes.asnumpy()
    except RuntimeError as e:
        assert "Not all vectors have the same number of dimensions." in str(e)


def test_vectors_with_empty_words():
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        vector = text.Vectors(PRE_TRAINING_WORD_EMPTY_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
        testString = ['The', '.', 'THAT', 'of', 'am']
        testRes = vector.lookup(testString, "True")
        testRes.asnumpy()
    except RuntimeError as e:
        assert "Unexpected error. The count of `unknown_init`'s element is different with word vector." in str(e)


def test_vectors_from_file():
    vector = text.Vectors(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=None, max_vectors=None)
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
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = 5
    vector = text.Vectors(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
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
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    vector = text.Vectors(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=myUnk, max_vectors=None)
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
    vector = text.Vectors(PRE_TRAINING_WORD_WITH_INFO_FILE, unknown_init=None, max_vectors=None)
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
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        text.Vectors(PRE_TRAINING_NOT_EXIST_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
    except FileNotFoundError as e:
        assert str(e) == "Sorry, the file does not exist."


def test_vectors_lookup_lowercase():
    vector = text.Vectors(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=None, max_vectors=None)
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
    vector = text.Vectors(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=None, max_vectors=None)
    res = Tensor([0.418, 0.24968, -0.41242, 0.1217, 0.34527])
    testRes = vector.lookup("The", True)
    testRes_array = testRes.asnumpy()
    res_array = res.asnumpy()
    assert np.array_equal(res_array, testRes_array)


def test_vectors_with_wrong_info():
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        vector = text.Vectors(PRE_TRAINING_WORD_WITH_WRONG_INFO_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
        testString = ['The', '.', 'THAT', 'of', 'am']
        testRes = vector.lookup(testString, "True")
        testRes.asnumpy()
    except RuntimeError as e:
        assert "Unexpected error. The token is 1-dimensional." in str(e)


def test_vectors_with_wrong_max_vectors():
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = -1
    try:
        text.Vectors(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
    except ValueError as e:
        assert str(e) == "Input max_vectors must be greater than 0."


def test_vectors_with_wrong_type1():
    myUnk = Tensor(np.array([-1, -1, -1, -1]))
    myMaxVectors = 1.0
    try:
        text.Vectors(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
    except TypeError as e:
        assert str(e) == "Argument max_vectors with value 1.0 is not of type [<class 'int'>], but got <class 'float'>."


def test_vectors_with_wrong_type2():
    myUnk = Tensor(np.array([-1, -1, -1, -1]))
    myMaxVectors = "1"
    try:
        text.Vectors(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
    except TypeError as e:
        assert str(e) == "Argument max_vectors with value 1 is not of type [<class 'int'>], but got <class 'str'>."


def test_vectors_with_wrong_type3():
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        vector = text.Vectors(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
        testString = ['the', '.', 'that', 'of', 'am', 1.000]
        testRes = vector.lookup(testString)
        testRes.asnumpy()
    except TypeError as e:
        assert str(e) == "Argument tokens[5] with value 1.0 is not of type [<class 'str'>], but got <class 'float'>."


def test_vectors_with_wrong_type4():
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        vector = text.Vectors(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
        testString = 1.000
        testRes = vector.lookup(testString)
        testRes.asnumpy()
    except TypeError as e:
        assert str(e) == "Argument tokens with value 1.0 is not of type [<class 'str'>], but got <class 'float'>."


def test_vectors_with_wrong_type5():
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        vector = text.Vectors(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
        testString = ['The', '.', 'THAT', 'of', 'am']
        testRes = vector.lookup(testString, "True")
        testRes.asnumpy()
    except TypeError as e:
        s = "Argument lower_case_backup with value True is not of type [<class 'bool'>], but got <class 'str'>."
        assert str(e) == s


def test_vectors_with_wrong_type6():
    myUnk = np.array([-1, -1, -1, -1])
    myMaxVectors = 1.0
    try:
        text.Vectors(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
    except TypeError as e:
        s = "Argument unknown_init with value [-1 -1 -1 -1] "\
            "is not of type [<class 'mindspore.common.tensor.Tensor'>], but got <class 'numpy.ndarray'>."
        assert str(e) == s

def test_vectors_with_wrong_unknowninit():
    myUnk = Tensor(np.array([-1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        text.Vectors(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
    except TypeError as e:
        assert str(e) == "The count of `unknown_init`s element is different with word vector."


if __name__ == '__main__':
    test_vectors_with_dim_different()
    test_vectors_with_empty_words()
    test_vectors_from_file()
    test_vectors_from_file_myMaxVectors()
    test_vectors_from_file_myUnk()
    test_vectors_from_file_with_info()
    test_vectors_from_not_exist_file()
    test_vectors_lookup_lowercase()
    test_vectors_with_string()
    test_vectors_with_wrong_info()
    test_vectors_with_wrong_max_vectors()
    test_vectors_with_wrong_type1()
    test_vectors_with_wrong_type2()
    test_vectors_with_wrong_type3()
    test_vectors_with_wrong_type4()
    test_vectors_with_wrong_type5()
    test_vectors_with_wrong_type6()
    test_vectors_with_wrong_unknowninit()
