import random
import string
import numpy as np
import mindspore.pandas as mpd
from collections.abc import Iterable

def gen_keys(m):
    key_set = []
    for i in range(m):
        key = ''.join(random.choices(string.ascii_uppercase + string.digits, k=4))
        key_set.append(key)
    return key_set

def gen_data(n, key_set):
    data = []
    for i in range(n):
        value = random.randint(0, 100)
        key = random.choices(key_set)
        key = key[0]
        t = (key, value)
        data.append(t)
    return data

class KVIter:
    def __init__(self, dataset):
        self.index = 0
        self.dataset = dataset

    def __iter__(self):
        return self

    def __next__(self):
        try:
            data  = self.dataset[self.index]
        except IndexError:
            raise StopIteration
        self.index += 1
        return data

def add_value(data):
    key = data[0]
    value = data[1]
    return (key, value + 10)

def sub_value(data):
    key = data[0]
    value = data[1]
    return (key, value - 5)


def simple_reduce(data1, data2):
    key1 = data1[0]
    value1 = data1[1]
    key2 = data2[0]
    value2 = data2[1]
    return (key1, value1 + value2)

dataset = gen_data(10, gen_keys(5))
it = KVIter(dataset)
if isinstance(it, Iterable):
    print('iteratable')
else:
    print('oops')

par1 = mpd.stream_source(it)
par2 = par1.map(add_value)
par3 = par2.map(sub_value)
par4 = par3.reduce(simple_reduce)
result = mpd.debug(par4, pr_details=True, pr_stats=True)
print('result', result)

