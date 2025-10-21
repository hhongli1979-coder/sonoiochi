import numpy as np
import mindspore as ms
from mindspore import Tensor

# Basic scene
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
def test_remote_slide2():
    @ms.jit
    def func(x, a):
        y = 2 * x
        z = y + y
        t = x + x
        w = x
        if a > 0:
            w = x * x
        m = x - 2
        n = y + 5
        q = y - 1
        v = z + w + n + m + q + t
        return v

    x = Tensor(np.ones([90, 90, 200, 300]), ms.float32)
    out = func(x, Tensor(2))
    print(out)


# MakeTuple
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
