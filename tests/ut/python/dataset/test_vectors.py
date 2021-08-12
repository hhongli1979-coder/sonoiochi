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
import mindspore.dataset.text as text
from mindspore import Tensor


PRE_TRAINING_WORD_VECTORS_FILE = "../data/dataset/testVectors/vectors.txt"
PRE_TRAINING_NOT_EXIST_FILE = "../data/dataset/testVectors/not_exist.txt"

def test_from_file():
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

def test_from_file_myUnk():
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

def test_from_file_myMaxVectors():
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

def test_lookup_lowercase():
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

def test_from_not_exist_file():
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        text.Vectors(PRE_TRAINING_NOT_EXIST_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
    except FileNotFoundError as e:
        assert str(e) == "Sorry, the file does not exist."

def test_with_wrong_max_vectors():
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = -1
    try:
        text.Vectors(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
    except ValueError as e:
        assert str(e) == "max_vectors cannot be less than or equal to zero."

def test_with_not_wrong_unknowninit():
    myUnk = Tensor(np.array([-1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        text.Vectors(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
    except TypeError as e:
        assert str(e) == "The count of `unknown_init`s element is different with word vector."

<<<<<<< HEAD
def test_fasttext_from_file():
    vector = text.FastText(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=None, max_vectors=None)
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

def test_fasttext_from_file_myUnk():
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    vector = text.FastText(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=myUnk, max_vectors=None)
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

def test_fasttext_from_file_myMaxVectors():
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = 5
    vector = text.FastText(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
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

def test_fasttext_lookup_lowercase():
    vector = text.FastText(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=None, max_vectors=None)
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

def test_fasttext_from_not_exist_file():
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        text.FastText(PRE_TRAINING_NOT_EXIST_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
    except FileNotFoundError as e:
        assert str(e) == "Sorry, the file does not exist."

def test_fasttext_with_wrong_max_vectors():
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = -1
    try:
        text.FastText(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
    except ValueError as e:
        assert str(e) == "max_vectors cannot be less than or equal to zero."

def test_fasttext_with_not_wrong_unknowninit():
    myUnk = Tensor(np.array([-1, -1, -1, -1]))
    myMaxVectors = 5
    try:
        text.FastText(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
    except TypeError as e:
        assert str(e) == "The count of `unknown_init`s element is different with word vector."

=======
>>>>>>> 2e2b3b55dd ([fix] [assistant] [I3ZSQM] add new data operator Vectors)
if __name__ == '__main__':
    test_from_file()
    test_from_file_myUnk()
    test_from_file_myMaxVectors()
    test_lookup_lowercase()
    test_with_wrong_max_vectors()
    test_from_not_exist_file()
    test_with_not_wrong_unknowninit()
<<<<<<< HEAD
    test_fasttext_from_file()
    test_fasttext_from_file_myUnk()
    test_fasttext_from_file_myMaxVectors()
    test_fasttext_lookup_lowercase()
    test_fasttext_with_wrong_max_vectors()
    test_fasttext_from_not_exist_file()
    test_fasttext_with_not_wrong_unknowninit()
=======
>>>>>>> 2e2b3b55dd ([fix] [assistant] [I3ZSQM] add new data operator Vectors)
