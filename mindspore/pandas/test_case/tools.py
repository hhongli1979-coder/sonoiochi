import time
import numpy as np
from functools import wraps


row = 100000000
col = 4


def timer(func_or_times):
    if callable(func_or_times): # func
        func = func_or_times
        def wrapper(*args, **kwargs):
            start = time.time()
            ret = func(*args, **kwargs)
            end = time.time()
            print(f"\nfunction[{func.__name__}] cost time: {end - start:.5f} s")
            return ret

        return wrapper
    else: # times
        times = func_or_times
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                deltas = []
                for _ in range(times):
                    start = time.time()
                    ret = func(*args, **kwargs)
                    end = time.time()
                    deltas.append(end - start)
                delta_str = ', '.join(f'{k:.5f}' for k in deltas)
                print(f"\nfunction[{func.__name__}] cost time: mean({delta_str})={np.mean(deltas):.5f} s")
                return ret
            return wrapper
        return decorator


def CreateNumpyData(r=row, c=col):
    np.random.seed(0)
    data = np.random.uniform(low=0, high=10, size=(r, c)).astype(np.float32)
    return data


def PrintCostTime(start, end, op_name=""):
    print("{}cost time: [{:.5f} s]".format(op_name + " ", end - start))


def PrintResult(result, name=""):
    print("{}result: {}".format(name + " ", result))


@timer(10)
def Func():
    print("call ", __name__)


class Profiler:
    def __init__(self) -> None:
        self.array = CreateNumpyData(10000000, 4)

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
