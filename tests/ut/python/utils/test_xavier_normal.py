import math
from functools import reduce
import numpy as np

import mindspore as ms
import torch
import mindspore.common.initializer as init


def test_init_xavier_normal():
    """ test_init_xavier_normal """
    gain = 1.2
    tensor1 = init.initializer(init.XavierNormal(gain=gain), [
                               200, 200], ms.float32).init_data()
    tensor2 = init.initializer(init.XavierNormal(), [
                               400, 500], ms.float32).init_data()
    tensor3 = init.initializer(init.XavierNormal(gain=gain), [
                               500, 500], ms.float32).init_data()
    tensor4 = init.initializer(init.XavierNormal(), [
                               500, 500], ms.float32).init_data()
    tensor5 = init.initializer(
        'xavier_normal', [500, 500], ms.float32).init_data()
    tensor6 = init.initializer(
        'xavier_normal', [200, 200], ms.float32).init_data()
    tensor_dict = {tensor1: gain, tensor2: None, tensor3: gain,
                   tensor4: None, tensor5: None, tensor6: None}

    for tensor, gain_value in tensor_dict.items():
        if gain_value is None:
            gain_value = 1
        shape = tensor.asnumpy().shape
        torch_tensor = torch.nn.init.xavier_normal_(
            torch.zeros(shape), gain_value).numpy()
        ms_tensor = tensor.asnumpy()
        assert np.allclose(np.mean(torch_tensor),
                           np.mean(ms_tensor), 0.01, 0.01)
        assert np.allclose(np.std(torch_tensor), np.std(ms_tensor), 0.01, 0.01)


if __name__ == "__main__":
    test_init_xavier_normal()
