from functools import reduce
from locale import D_FMT

def map_fn(fn, **kwargs):
    # create function that will be called on each partition
    out_fn = (lambda df: list(map(lambda x: fn(x, **kwargs), df)))
    return out_fn

def _reduce(val, fn):
    r =val[0]
    for i in val[1:]:
        r = fn(r,i)
    return r
def reduce_fn(fn, **kwargs):
    # create function that will be called on each partition
    out_fn = (lambda df: _reduce(df, fn))
    return out_fn
def _reduce_map(val, reduce_fn, map_fn):
    r =val[0]
    for i in val[1:]:
        r = reduce_fn(r,i)
    r = map_fn(r)
    return r
def reduce_map_fn(reduce_fn, map_fn, **kwargs):
    # create function that will be called on each partition
    out_fn = (lambda df: _reduce_map(df, reduce_fn, map_fn))
    return out_fn

def _flat_map(df, fn):
    l = []
    for x in df:
        l.extend(fn(x))
    return l
def flat_map_fn(fn, **kwargs):
    # create function that will be called on each partition
    out_fn = (lambda df: _flat_map(df, lambda x: (fn(x, **kwargs))))
    return out_fn

def filter_fn(fn):
    out_fn = (lambda df: list(filter(lambda x: fn(x), df)))
    return out_fn

def _reduce_key(list_data, merge_fn):
    d = {}
    for row in list_data:
        key = row[0]
        if len(row) == 2:
            data = row[1]
        else:
            data = row[1:]
        if key in d:
            d[key] = merge_fn(d[key], data)
        else:
            d[key] = data
    return [d]

def groupby_reduce_fn(merge_fn):
    # create function that will be called on each partition
    return (lambda df: _reduce_key(df,merge_fn))

def _merge_dict(d1,d2, merge_fn):
    # dictionary is 1st and only element of list
    d1 = d1[0]
    d2 = d2[0]
    for key in d2.keys():
        if key in d1:
           d1[key] = merge_fn(d1[key], d2[key])
        else:
           d1[key] = d2[key]
    return [d1]

def merge_dict_fn(merge_fn):
    # create function that will be called on each partition
    return (lambda v1,v2: _merge_dict(v1,v2, merge_fn))

def dictionary_to_list_fn():
    return (lambda d:list(d[0].items()))

import os
def create_dir(dir):
    os.mkdir(dir)

def _saveAsTextFile(df, dir, **kwargs):
    row_idx = kwargs.pop("coord", None)[0]
    filename = dir + "/part-" + str(row_idx).zfill(5)
    with open(filename, "w") as f:
        for i in df:
            print(i, file=f)
    return df

def saveAsTextFile(dir):
    def out_fn(df, **kwargs):
        _saveAsTextFile(df, dir, **kwargs)
    return out_fn

def _keyed_reduce(list_data, fn):
    result = []
    for row in list_data:
        key = row[0]
        unmerged_data = row[1]
        r = unmerged_data[0]
        for v in unmerged_data[1:]:
            r = fn(r, v)
        result.append((key, r))
    return result

def keyed_reduce_fn(fn, **kwargs):
    out_fn = (lambda df: _keyed_reduce(df, fn))
    return out_fn
