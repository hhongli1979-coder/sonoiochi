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
# ============================================================================
import numpy as np
import random
import string
import time

import mindspore.pandas as mpd


def reducebykey_fn(v1, v2):
    v1.extend(v2)
    return v1

def gen_keys(m):
    key_set = []
    for i in range(m):
        key = ''.join(random.choices(string.ascii_uppercase + string.digits, k=4))
        key_set.append(key)
    return key_set

def gen_data(n, key_set):
    data = []
    for i in range(n):
        vsize = random.randint(4, 10)
        value = list(np.random.randint(1000, size=vsize))
        #key = random.randint(0, 4)
        key = random.choices(key_set)
        key = key[0]
        t = (key, value)
        #print(t)
        data.append(t)
    return data

def reduceByKey_ori_test(data):
    mpd.config.use_shuffle_actor = False
    bag1 = mpd.Parallel(data)
    print('bag1', bag1)
    t1 = time.time()
    bag1 = bag1.reduceByKey(reducebykey_fn)
    mat1 = bag1.values
    t2 = time.time()
    r1 = t2-t1
    return mat1, r1

def reduceByKey_test(data):
    mpd.config.use_shuffle_actor = True
    bag2 = mpd.Parallel(data)
    print('bag2', bag2)
    t1 = time.time()
    bag2 = bag2.reduceByKey(reducebykey_fn)
    mat2 = bag2.values
    t2 = time.time()
    r2 = t2-t1
    return mat2, r2

def perf_compare_test():
    data = gen_data(10000, gen_keys(100))
    mat1, r1, mat2, r2 = [None]*4
    mat1, r1 = reduceByKey_ori_test(data)
    mat2, r2 = reduceByKey_test(data)
    print('bag1', mat1)
    print('bag2', mat2)
    print('reducebykey time', r1)
    print('reducebykey with actor time', r2)

def clean_up_test():
    mpd.config.use_shuffle_actor = True
    data1 = gen_data(10, gen_keys(4))
    data2 = gen_data(10, gen_keys(4))
    print('data1', data1)
    print('data2', data2)
    bag1 = mpd.Parallel(data1)
    bag1 = bag1.reduceByKey(reducebykey_fn)
    mat1 = bag1.values
    bag2 = mpd.Parallel(data2)
    bag2 = bag2.reduceByKey(reducebykey_fn)
    mat2 = bag2.values
    print('mat1', mat1)
    print('mat2', mat2)

perf_compare_test()
clean_up_test()
