import time
import numpy as np

row = 100000000
col = 4


def timer(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        ret = func(*args, **kwargs)
        end = time.time()
        print(
            "\nfunction[{}] cost time: {:.5f} s".format(func.__name__, (end - start))
        )
        return ret

    return wrapper


def CreateNumpyData(r=row, c=col):
    np.random.seed(0)
    data = np.random.uniform(low=0, high=10, size=(r, c))
    return data


def PrintCostTime(start, end, op_name=""):
    print("{}cost time: [{:.5f} s]".format(op_name + " ", end - start))


def PrintResult(result, name=""):
    print("{}result: {}".format(name + " ", result))


@timer
def Func():
    print("call ", __name__)


class Profiler:
    def __init__(self):
        pass

    def teardown(self):
        pass

    @timer
    def mindspore_run(self):
        pass

    @timer
    def pandas_run(self):
        pass

    def profile(self):
        pass


if __name__ == "__main__":
    Func()
