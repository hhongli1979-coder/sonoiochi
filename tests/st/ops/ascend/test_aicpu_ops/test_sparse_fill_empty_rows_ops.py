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
# ============================================================================

import random
from numpy.core.fromnumeric import shape
import tensorflow as tf
import numpy as np

#'''
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
#'''
def fuzz_branch():
    with tf.Session() as sess:
        indices_tensor = [[0,0]]
        values_tensor = [1]
        dense_shape_tensor = [5,6]
        default_value_tensor = 77
        indices=tf.constant(indices_tensor,dtype=tf.int64)
        values=tf.constant(values_tensor,dtype=tf.int64)
        dense_shape=tf.constant(dense_shape_tensor,dtype=tf.int64)
        default_value=tf.constant(default_value_tensor,dtype=tf.int64)

        res=tf.compat.v1.raw_ops.SparseFillEmptyRows(indices=indices,values=values,dense_shape=dense_shape,default_value=default_value)
        data = sess.run(res)
        print(data)

        # dtod=P.Abs()
        dtod=P.SparseFillEmptyRows()
        print(dtod(Tensor(indices_tensor),Tensor(values_tensor),Tensor(dense_shape_tensor),Tensor(default_value_tensor)))
        



fuzz_branch()