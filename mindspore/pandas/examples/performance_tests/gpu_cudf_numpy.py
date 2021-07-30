from tools import *
import numpy as np
import cudf as pd_cudf


@timer(10)
def cudf_graph_test(x: pd_cudf.DataFrame):
    out = x.mul(x)
    out = out.add(1)
    out = out.mul(x)
    out = out.add(1)
    out = out.mul(x)
    out = out.add(1)
    out = out.mul(x)
    out = out.add(1)
    out = out.mul(x)
    out = out.add(1)
    out = out.mul(x)
    out = out.add(1)
    out = out.mul(x)
    out = out.add(1)
    out = out.mul(x)
    out = out.add(1)
    out = out.mul(x)
    out = out.add(1)
    out = out.mul(x)
    out = out.add(1)
    return out


size = 5000

if __name__ == '__main__':
    x = pd_cudf.DataFrame(data=np.ones(shape=[size, size]), dtype=np.float32)
    bias = pd_cudf.DataFrame(data=np.random.random(size).reshape((size,)), dtype=np.float32)

    cudf_graph_test(x)
