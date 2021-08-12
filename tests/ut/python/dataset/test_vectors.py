# Copyright 2020-2021 Huawei Technologies Co., Ltd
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
PRE_TRAINING_WORD_CHARNGRAM_FILE = "../data/dataset/testVectors/CharNGram_20.txt"


# 'the' ',' '.' 'of' 'to' 'and' 'in' 'a' 'for' 'that' 'on' 'is'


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
    assert np.array_equal(res_array, testRes_array) == True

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
    assert np.array_equal(res_array, testRes_array) == True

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
    assert np.array_equal(res_array, testRes_array) == True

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
    assert np.array_equal(res_array, testRes_array) == True
      
if __name__ == '__main__':
    test_from_file()
    test_from_file_myUnk()
    test_from_file_myMaxVectors()
    test_lookup_lowercase()
