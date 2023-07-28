import sys
import numpy as np
import mindspore
import mindspore.nn as nn
from mindspore import Tensor, RowTensor, SparseTensor, COOTensor, CSRTensor
from mindspore.common import dtype
from mindspore.ops import operations as P
from mindspore._c_expression import typing
from mindspore._c_expression import MapTensor_
from mindspore._c_expression import ParamInfo
from mindspore._c_expression import MetaTensor

class TestA:
    def __init__(self):
        pass
    def new_func(self):
        pass

class TestB:
    def __init__(self):
        pass
    def new_func(self):
        pass

class TestC(TestA):
    def __init__(self):
        self.c = 1
        pass

def get_objectA():
    return TestA()

def get_objectB():
    return TestB()

def get_objectC():
    return TestC()

ms_data_type = [mindspore.int32, mindspore.float32]
np_data_type = [np.int32, np.float32]
tr_data_type = [dtype.int32, dtype.float32]

def create_object(tp, *args):
    if (tp == 1):
        return list(args)
    elif (tp == 2):
        return tuple(args)
    elif (tp == 3):
        return set(args)
    elif (tp == 4):
        return frozenset(args)
    elif (tp == 5):
        return {args[0][i]:args[1][i] for i in range(len(args[0]))}
    elif (tp == 6):
        return complex(args[0], args[1])
    elif (tp == 7):
        return slice(args[0], args[1], args[2])
    elif (tp == 8):
        if (args[0] == 0):
            a = TestA()
            return a.new_func
        else:
            b = TestB()
            return b.new_func
    elif (tp == 9):
        return np.random.randn(*list(args))
    elif (tp == 10):
        return ms_data_type[args[0]]
    elif (tp == 11):
        return MapTensor_(Tensor(np.random.randn(*list(args[0])).astype(np_data_type[args[1]])),
          Tensor(np.random.randn(*list(args[2])).astype(np_data_type[args[3]])), 'normal', 1, sys.maxsize)
    elif (tp == 12):
        return Tensor(np.random.randn(*list(args[0])).astype(np_data_type[args[1]]))
    elif (tp == 13):
        p = ParamInfo()
        p.requires_grad = (args[0] == 0)
        return p
    elif (tp == 14):
        mt = MetaTensor(tr_data_type[args[0]], args[1])
        mt.param_info = ParamInfo()
        mt.param_info.requires_grad = (args[2] == 0)
        return mt
    elif (tp == 15):
        indices = Tensor(args[0])
        values = Tensor(args[1], dtype=ms_data_type[args[2]])
        shape = args[3]
        return RowTensor(indices, values, shape)
    elif (tp == 16):
        indices = Tensor(args[0])
        values = Tensor(args[1], dtype=ms_data_type[args[2]])
        shape = args[3]
        return COOTensor(indices, values, shape)
    elif (tp == 17):
        indptr = Tensor(args[0], dtype=mindspore.int32)
        indices = Tensor(args[1], dtype=mindspore.int32)
        values = Tensor(args[2], dtype=ms_data_type[args[3]])
        shape = args[4]
        return CSRTensor(indptr, indices, values, shape)
    elif (tp == 18):
        return P.Conv2D(args[0], args[1], pad_mode='pad', pad=args[2])
    elif (tp == 19):
        return nn.Conv2d(args[0], args[1], args[2], has_bias=False, weight_init='normal')
