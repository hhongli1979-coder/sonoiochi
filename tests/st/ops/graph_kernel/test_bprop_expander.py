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
# ============================================================================

import numpy as np
import pytest
import mindspore.context as context
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as P
from mindspore.ops.operations import _grad_ops as G
import time
import os


def func_time_required(func_name):
    def wrapper(*args, **kwargs):
        t0 = time.time()
        result = func_name(*args, **kwargs)
        t1 = time.time()
        print(" running: %.3lf ms" % ((t1 - t0) * 1000))
        return result
    return wrapper


class MatMulNet(Cell):
    def __init__(self):
        super(MatMulNet, self).__init__()
        self.matmul = P.MatMul()

    def construct(self, x, y):
        return self.matmul(x, y)


class MatMulCustomNet(Cell):
    def __init__(self, fn, out_shapes, out_dtypes):
        super(MatMulCustomNet, self).__init__()
        self.matmulgrad = P.Custom(fn, out_shapes, out_dtypes, "pyfunc")

    def construct(self, a, b, c, d):
        return self.matmulgrad(a, b, c, d)


def matmul_test():
    target = "GPU"
    context.set_context(device_target=target)
    context.set_context(mode=context.PYNATIVE_MODE)
    x = Tensor(np.ones([32, 32]).astype(np.float32))
    y = Tensor(np.ones([32, 32]).astype(np.float32))
    t = None
    repeat_times = int(os.environ.get("REPEAT_TIMES", "1"))
    print("test MatMul repeat times:", repeat_times, ", target:", target, end=', ')
    net = MatMulNet()
    t = net(x, y)
    @func_time_required
    def run_net():
        global t
        for _ in range(repeat_times):
            t = net(x, y)
    run_net()
    print(t)


def matmulgrad_test():
    context.set_context(device_target="CPU")
    context.set_context(mode=context.GRAPH_MODE)
    context.set_context(enable_graph_kernel=True, graph_kernel_flags="--enable_expand_ops_only=Custom")
    a = Tensor(np.ones([32, 32]).astype(np.float32))
    b = Tensor(np.ones([32, 32]).astype(np.float32))
    c = Tensor(np.ones([32, 32]).astype(np.float32))
    d = Tensor(np.ones([32, 32]).astype(np.float32))
    net2 = MatMulCustomNet(lambda a, b, c, d: (a, b), ((32, 32), (32, 32)), (ms.float32, ms.float32))
    net2(a, b, c, d)


def test_matmul():
    matmul_test()
    matmulgrad_test()


test_matmul()
