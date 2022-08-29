'''
Author: q00475944 qianzehong@huawei.com
Date: 2022-07-20 16:21:22
LastEditors: q00475944 qianzehong@huawei.com
LastEditTime: 2022-07-20 16:44:53
FilePath: /mindspore/tests/ut/python/nn/test_adaptive_avg_pool_3d.py
'''
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor
import numpy as np
import torch

def test_net_single(output_size):
    x = np.random.randn(1, 32, 12, 12, 12)
    net = nn.AdaptiveAvgPool3d(output_size)
    torch_net = torch.nn.AdaptiveAvgPool3d(output_size)
    output = net(Tensor(x, ms.float32))
    output_torch = torch_net(torch.FloatTensor(x))
    assert output.asnumpy().shape == output_torch.numpy().shape

if __name__ == "__main__":
    test_net_single(6)
    test_net_single([6,3,4])
    test_net_single([6,3,None])