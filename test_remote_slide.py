import numpy as np
import mindspore as ms
from mindspore.nn import Cell
from mindspore.common import Tensor, Parameter
import mindspore.ops.operations as P
from mindspore import Profiler
from mindspore.profiler import ProfilerLevel, ProfilerActivity, AicoreMetrics


def profile_decorator(func):
    def wrapper(*args, **kwargs):
        profiler = Profiler(profiler_level=ProfilerLevel.Level0,
                    activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
                    aic_metrics=AicoreMetrics.AiCoreNone)
        result = func(*args, **kwargs)
        profiler.analyse()
        return result
    return wrapper

# Basic scene
@profile_decorator
def test_remote_slide0():
    @ms.jit
    def func(x):
        y = 2 * x
        z = y + y
        t = x + x
        w = x * x
        m = x - 2
        n = y + 5
        q = y - 1
        v = z + w + n + m + q + t
        return v

    x = Tensor(np.ones([90, 90, 200, 300]), ms.float32)
    print(func(x))


# Corner case
@profile_decorator
def test_remote_slide1():
    @ms.jit
    def func(x):
        y = 2 * x
        z = y + y
        t = x + x
        w = x * x
        m = x - 2
        n = y + 5
        q = y - 1
        v = z + w + n + m + q + t
        return v

    x = Tensor(np.ones([90, 90, 200, 400]), ms.float32)
    print(func(x))



# Control flow
@profile_decorator
def test_remote_slide2_1():
    @ms.jit
    def func(x, a):
        y = 2 * x
        z = y + y
        t = x + x
        w = x
        if a > 0:
            w = x * x
            b = w + z
            t = x + b
        else:
            w = x + 2
            t = x + z
        m = x - 2
        n = y + 5
        q = y - 1
        v = z + w + n + m + q + t
        return v

    x = Tensor(np.ones([90, 90, 200, 300]), ms.float32)
    out = func(x, Tensor(2))
    print(out)


@profile_decorator
def test_remote_slide2_2():
    @ms.jit
    def func(x, a, flag):
        y = 2 * x
        z = y + y
        t = x + x
        w = x
        if a > 0:
            w = x * x
            if flag:
                b = w + z
                t = x + b
            else:
                b = w - z
                t = x - b
        else:
            w = x + 2
            t = x + z
        m = x - 2
        n = y + 5
        q = y - 1
        v = z + w + n + m + q + t
        return v

    x = Tensor(np.ones([90, 90, 200, 300]), ms.float32)
    out = func(x, Tensor(2), Tensor(True))
    print(out)


@profile_decorator
def test_remote_slide2_3():
    @ms.jit
    def func(x, a, flag):
        y = 2 * x
        z = y + y
        t = x + x
        w = x
        if a > 0:
            w = x * x
            t = x + z
        else:
            w = x + 2
            if flag:
                b = w + z
                t = x + b
            else:
                b = w - z
                t = x - b
        m = x - 2
        n = y + 5
        q = y - 1
        v = z + w + n + m + q + t
        return v

    x = Tensor(np.ones([90, 90, 200, 300]), ms.float32)
    out = func(x, Tensor(2), Tensor(True))
    print(out)


# MakeTuple
@profile_decorator
def test_remote_slide3():
    @ms.jit
    def func(x):
        y = 2 * x
        z = y + y
        t = x + x
        w = x * x
        m = x - 2
        n = y + 5
        q = y - 1
        s = ms.mutable((m, q))
        v = z + w + n + s[0] + s[1] + t
        return v

    x = Tensor(np.ones([90, 90, 200, 400]), ms.float32)
    print(func(x))


# MakeTuple
@profile_decorator
def test_remote_slide4():
    @ms.jit
    def func(x):
        y = 2 * x
        z = y + y
        t = x + x
        w = x * x
        m = x - 2
        n = y + 5
        q = y - 1
        return (z, t + w + m + n + q)

    x = Tensor(np.ones([90, 90, 200, 400]), ms.float32)
    print(func(x))


@profile_decorator
def test_remote_slide5():
    class Block(Cell):
        def __init__(self):
            super(Block, self).__init__()
            self.transpose1 = P.Transpose()
            self.transpose2 = P.Transpose()
            self.transpose3 = P.Transpose()
            self.transpose4 = P.Transpose()
            self.real_div1 = P.RealDiv()
            self.real_div2 = P.RealDiv()
            self.batch_matmul1 = P.BatchMatMul()
            self.batch_matmul2 = P.BatchMatMul()
            self.add = P.Add()
            self.softmax = P.Softmax(-1)
            self.dropout = P.Dropout(0.9)
            self.expand_dims = P.ExpandDims()
            self.sub = P.Sub()
            self.mul = P.Mul()
            self.y = Parameter(Tensor(np.ones((8, 128, 128)).astype(np.float32)))

        @ms.jit
        def construct(self, x):
            transpose1 = self.transpose1(x, (0, 2, 1, 3))
            real_div1 = self.real_div1(transpose1, Tensor(2.37891))
            transpose2 = self.transpose2(x, (0, 2, 3, 1))
            real_div2 = self.real_div2(transpose2, Tensor(2.37891))
            batch_matmul1 = self.batch_matmul1(real_div1, real_div2)
            expand_dims = self.expand_dims(self.y, 1)
            sub = self.sub(Tensor([1.0]), expand_dims)
            mul = self.mul(sub, Tensor([-0.0001]))
            add = self.add(mul, batch_matmul1)
            soft_max = self.softmax(add)
            dropout = self.dropout(soft_max)
            transpose3 = self.transpose3(x, (0, 2, 1, 3))
            batch_matmul2 = self.batch_matmul2(dropout[0], transpose3)
            transpose4 = self.transpose4(batch_matmul2, (0, 2, 1, 3))
            return transpose4

    net = Block()
    x = Tensor(np.ones((8, 128, 16, 32000)).astype(np.float32))
    y = net(x)
    print(y)