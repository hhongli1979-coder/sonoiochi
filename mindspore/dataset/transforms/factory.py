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

_count = 0
_kv = {}
class PandasSumCount:
    def __init__(self, axis=1):
        
        #self.axis = axis
        self.axis = axis
        print("In SumCount")
    def __call__(self,df):
        #print("input DF", df, flush=True)
        result = orig_pd.DataFrame(
                {
                    "sum": df.sum(axis=self.axis),
                    "count": df.count(axis=self.axis),
                 }
                )
        #print("output DF", result, flush=True)
        #return result
        return result if self.axis else result.T
class PandasReduceMean:
    def __init__(self, axis=1):
        
        #self.axis = axis
        self.axis = axis
    def __call__(self,df):
        if self.axis:
          sum_val = df["sum"]
          count_val = df["count"]
        else:
          sum_val = df.loc["sum"]
          count_val = df.loc["count"]
        sum_val = sum_val.sum(axis=self.axis)
        count_val = count_val.sum(axis=self.axis)
        return sum_val/count_val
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
class Get:
    def __init__(self):
        pass
    def __call__(self, d):
        global _kv
        #print("ROBIN: get", d, _kv,flush=True)
        if type(d) == list:
            #print("ROBIN: get list", d, flush=True)
            for i in range(len(d)):
                #print("ROBIN: get list i",i, d, flush=True)
                if len(d) > 1:
                  e = _kv.pop(d[i])
                else:
                  e = _kv.pop(d)
                if i == 0:
                   all_e = e
                if i > 1:
                   all_e = all_e.concat(e)
            print("ROBIN: get element",d,"result", all_e)
            return all_e

        if d.size ==1:
            e = _kv.pop(int(d))
            return e
        for i in range(d.size):
            e = _kv.pop(d[i])
            if i == 0:
                all_e = e
            if i > 1:
                all_e = all_e.concat(e)
        print("ROBIN: get element",d,"result", all_e)
        return all_e
class Put:
    def __init__(self):
        pass
    def __call__(self, df):
        print("ROBIN: put", df)
        global _count
        global _kv
        if type(df) == list:
            ret_list=[]
            for e in df:
                i = _count
                _count = _count + 1
                _kv[i] = e
                ret_list.append(i)
            print("ROBIN: put element",df ,"in loc", ret_list, flush=True)
            return ret_list
        else:
            i = _count
            _count = _count + 1
            _kv[i] = df
            print("ROBIN: put element",df ,"in loc", i, flush=True)
            return np.array(i)
def pandas_factory(fn_name, fn_args):
    ##todo -- parse fn_args
    if fn_name == "SumCount":
        return PandasSumCount() 
    elif fn_name == "ReduceMean":
        return PandasReduceMean() 
    elif fn_name == "Sum":
        return PandasSum() 
    elif fn_name == "CSVReader":
        return PandasAdd(1) 
    elif fn_name == "Get":
        return Get()
    elif fn_name == "Put":
        return Put()

    else:
        print("Function", fn_name, " not supported in pandas_factory for now", flush=True)


def me_factory(fn_name, fn_args):
    ##todo -- parse fn_args
    print("Function", fn_name, " not supported in me_factory for now", flush=True)


