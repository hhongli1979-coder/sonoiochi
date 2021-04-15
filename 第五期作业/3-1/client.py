import numpy as np
from mindspore_serving.client import Client


def run_sub_common():
    """invoke servable sub method sub_common"""
    client = Client("localhost", 5500, "sub", "sub_common")
    instances = []

    # instance 1
    x1 = np.asarray([[20, 21], [2, 9]]).astype(np.float32)
    x2 = np.asarray([[19, 97], [11, 30]]).astype(np.float32)
    instances.append({"x1": x1, "x2": x2})

    # instance 2
    x1 = np.asarray([[22, 22], [12, 12]]).astype(np.float32)
    x2 = np.asarray([[11, 1], [23, 32]]).astype(np.float32)
    instances.append({"x1": x1, "x2": x2})

    # instance 3
    x1 = np.asarray([[32, 33], [31, 31]]).astype(np.float32)
    x2 = np.asarray([[3, 3], [3, 3]]).astype(np.float32)
    instances.append({"x1": x1, "x2": x2})

    result = client.infer(instances)
    print(result)


def run_sub_cast():
    """invoke servable sub method sub_cast"""
    client = Client("localhost", 5500, "sub", "sub_cast")
    instances = []
    x1 = np.ones((2, 2), np.int32)
    x2 = np.ones((2, 2), np.int32)
    instances.append({"x1": x1, "x2": x2})
    result = client.infer(instances)
    print(result)


if __name__ == '__main__':
    run_sub_common()
    run_sub_cast()
