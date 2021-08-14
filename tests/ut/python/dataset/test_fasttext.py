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


def test_from_file_FastText():
    myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
    myMaxVectors = 5
    fasttext = text.FastText(PRE_TRAINING_WORD_VECTORS_FILE, unknown_init=myUnk, max_vectors=myMaxVectors)
    testString = ['the', '.', 'that', 'of', 'am']
    res = Tensor([[0.418, 0.24968, -0.41242, 0.1217, 0.34527],
                  [0.15164, 0.30177, -0.16763, 0.17684, 0.31719],
                  [-1, -1, -1, -1, -1],
                  [0.70853, 0.57088, -0.4716, 0.18048, 0.54449],
                  [-1, -1, -1, -1, -1]])
    testRes = fasttext.lookup(testString)
    testRes_array = testRes.asnumpy()
    res_array = res.asnumpy()
    assert np.array_equal(res_array, testRes_array) == True


if __name__ == '__main__':
    test_from_file_FastText()
