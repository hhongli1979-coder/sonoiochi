# Copyright 2019 Huawei Technologies Co., Ltd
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
"""
The module transforms.py_transform is implemented based on Python. It provides common
operations including OneHotOp.
"""
from .validators import check_one_hot_op, check_compose_list, check_random_apply, check_transforms_list, \
    check_compose_call
from .c_transforms import TensorOperation
import numpy as np
import pandas as orig_pd
import json

_count = 0
_kv = {}
class PandasSumCount:
    def __init__(self, args_dict):
        self.axis = args_dict["axis"]

    def __call__(self, df):
        result = orig_pd.DataFrame(
                {
                    "sum": df.sum(axis=self.axis),
                    "count": df.count(axis=self.axis),
                 }
                )
        result = result if self.axis else result.T
        return result

class NumpySumCount:
    def __init__(self, args_dict):
        self.axis = args_dict["axis"]

    def __call__(self, inp):
        if isinstance(inp, orig_pd.DataFrame):
            cols = inp.columns.to_numpy()
            inds = inp.index.to_numpy()
            arr = inp.to_numpy()
        sum = np.sum(arr, self.axis)
        count = np.ones(sum.shape)*arr.shape[1] if self.axis else np.ones(sum.shape)*arr.shape[0]
        if self.axis == 1:
            cols = inds
        result = np.stack([sum, count, cols])
        # print("DESSY: NumpySumCount result: {}, sum: {}, cols: {}".format(result.dtype, sum.dtype, cols.dtype))
        return result

class PandasReduceMean:
    def __init__(self, args_dict):
        self.axis = args_dict["axis"]

    def __call__(self, df):
        if self.axis:
          sum_val = df["sum"]
          count_val = df["count"]
        else:
          sum_val = df.loc["sum"]
          count_val = df.loc["count"]
        if not isinstance(sum_val, orig_pd.Series):
          sum_val = sum_val.sum(axis=self.axis)
          count_val = count_val.sum(axis=self.axis)
        return sum_val/count_val

class NumpyReduceMean:
    def __init__(self, args_dict):
        self.axis = args_dict["axis"]

    def __call__(self, arr):
        # print("DESSY: NumpyReduceMean starts :", arr, arr.shape, type(arr))
        if arr.ndim == 2:
            sum_val = arr[0]
            count_val = arr[1]
            col_names = arr[2]
        else:
            sum_val = []
            count_val = []
            for i in range(arr.shape[0]):
                sum_val.append(arr[i][0])
                count_val.append(arr[i][1])
            sum_val = np.sum(np.asarray(sum_val), axis=0)
            count_val = np.sum(np.asarray(count_val), axis=0)
            col_names = arr[0][-1]
        # print("DESSY: NumpyReduceMean result: ", sum_val/count_val)
        # print("DESSY: columns: ", col_names)
        return np.stack([sum_val/count_val, col_names])

class PandasAdd:
    def __init__(other, axis='columns', level=None, fill_value=None):
        self.other = other
        self.axis= axis
        self.level=level
        self.fill_value = fill_value

    def __call__(df):
        return df.add(self.other)

_kv = {}
_count = 0
_class_id = 0
class Get:
    def __init__(self):
        global _class_id
        _class_id+= 1
        self.class_id = _class_id

    def __call__(self, d):
        global _kv
        #print("ROBIN: get", d, _kv,flush=True)
        if type(d) == list:
            #print("ROBIN: get list", d, flush=True)
            e = []
            for i in range(len(d)):
                if len(d) > 1:
                    e.append(_kv.pop(d[i]))
                else:
                    e.append(_kv.pop(d))
                #print("ROBIN: get list class id", self.class_id," i ",i, d, flush=True)
            all_e = orig_pd.concat(e, join="inner")
            #print("ROBIN: get list class id", self.class_id," e ",e, d, flush=True)
            return all_e

        if d.size ==1:
            e = _kv.pop(int(d))
            # print("ROBIN: get single class id", self.class_id," e ", e, d, flush=True)
            return e
        e=[]
        for i in range(d.size):
            # print("ROBIN: get list class id", self.class_id," i ",i, d, flush=True)
            e.append(_kv.pop(d[i]))
        if all(isinstance(v, np.ndarray) for v in e):
            all_e = np.stack(e)
        else:
            all_e = orig_pd.concat(e, join="inner")
        #print("ROBIN: get list class id", self.class_id," e ",e, d, flush=True)
        return all_e

class Put:
    def __init__(self):
        global _class_id
        #_class_id+= 1
        self.class_id = _class_id
        pass
    def __call__(self, df):
        global _count
        global _kv
        if type(df) == list:
            ret_list=[]
            for e in df:
                i = _count
                _count = _count + 1
                _kv[i] = e
                ret_list.append(i)
            return ret_list
        else:
            i = _count
            _count = _count + 1
            _kv[i] = df
            return np.array(i)

def read_csv(filename):
    #print("In read_csv", filename, flush=True)
    if not isinstance(filename, str):
        print("Bad filename.. temp use test1.csv")
        #filename = "test.csv"
    return orig_pd.read_csv(filename)

class PandasReadCSV:
    """docstring for PandasReadCSV."""
    def __init__(self, args_dict):
        super(PandasReadCSV, self).__init__()
        self.kwargs = args_dict

    def __call__(self, f):
        return orig_pd.read_csv(f, **self.kwargs)

class PandasDataFrame:
    """docstring for PandasDataFrame."""
    def __init__(self, args_dict):
        super(PandasDataFrame, self).__init__()
        self.kwargs = args_dict

    def __call__(self, d):
        return orig_pd.DataFrame(d, **self.kwargs)

def pandas_factory(fn_name, fn_args):
    kwargs = None
    if fn_args != "":
        kwargs = json.loads(fn_args)
    if fn_name == "SumCount":
        return PandasSumCount(kwargs)
    elif fn_name == "ReduceMean":
        return PandasReduceMean(kwargs)
    elif fn_name == "Sum":
        return PandasSum()
    elif fn_name == "Get":
        return Get()
    elif fn_name == "Put":
        return Put()
    elif fn_name == "ReadCSV":
        ##return read_csv
        ##return orig_pd.read_csv
        return PandasReadCSV(kwargs)
    elif fn_name == "DataFrame":
        return PandasDataFrame(kwargs)
    else:
        print("Function", fn_name, " not supported in pandas_factory for now", flush=True)

def numpy_factory(fn_name, fn_args):
    kwargs = None
    if fn_args != "":
        kwargs = json.loads(fn_args)
    if fn_name == "SumCount":
        return NumpySumCount(kwargs)
    elif fn_name == "ReduceMean":
        return NumpyReduceMean(kwargs)
    elif fn_name == "Get":
        return Get()
    elif fn_name == "Put":
        return Put()
    elif fn_name == "ReadCSV":
        return PandasReadCSV(kwargs)
    elif fn_name == "DataFrame":
        return PandasDataFrame(kwargs)
    else:
        print("Function", fn_name, " not supported in numpy_factory for now", flush=True)


def me_factory(fn_name, fn_args):
    ##todo -- parse fn_args
    print("Function", fn_name, " not supported in me_factory for now", flush=True)
