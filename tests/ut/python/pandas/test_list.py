import numpy as np
import random
import string
import time

import mindspore.pandas as mpd


def reducebykey_fn(v1, v2):
    v1.extend(v2)
    return v1

key_set = []
for i in range(1000):
    key = ''.join(random.choices(string.ascii_uppercase + string.digits, k=4))
    key_set.append(key)

data = []
for i in range(100000):
    vsize = random.randint(4, 10)
    value = list(np.random.randint(1000, size=vsize))
    #key = random.randint(0, 4)
    key = random.choices(key_set)
    key = key[0]
    t = (key, value)
    #print(t)
    data.append(t)

'''
value = list(np.random.randint(1000, size=1000))
t = (5, value)
print(t)
data.append(t)
'''

def reduceByKey_ori_test(data):
    bag1 = mpd.Parallel(data)
    print('bag1', bag1)
    t1 = time.time()
    bag1 = bag1.reduceByKey_1(reducebykey_fn)
    mat1 = bag1.values
    t2 = time.time()
    r1 = t2-t1
    return mat1, r1


def reduceByKey_test(data):
    bag2 = mpd.Parallel(data)
    print('bag2', bag2)
    t1 = time.time()
    bag2 = bag2.reduceByKey(reducebykey_fn)
    mat2 = bag2.values
    t2 = time.time()
    r2 = t2-t1
    return mat2, r2

mat1, r1, mat2, r2 = [None]*4
mat1, r1 = reduceByKey_ori_test(data)
mat2, r2 = reduceByKey_test(data)
print('bag1', mat1)
print('bag2', mat2)
print('reduce time', r1)
print('reduce2 time', r2)
