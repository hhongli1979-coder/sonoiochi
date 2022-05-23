import random
import numpy as np
import pytest
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.common import dtype as mstype
import mindspore.ops as ops
from functools import reduce
import torch

# 输入为int时，输出为float32，因此误差按float32考虑
double_bound = 1e-5
float_bound = 1e-4
half_bound = 1e-3

reduction_list = ["none","mean","sum"]
swap_lsit = [True,False]


# 定义单算子网络
class NetTripletMarginLoss(nn.Cell):
    # 对算子初始化
    def __init__(self, p=2, swap=False, eps=1e-6, reduction="mean"):
        super(NetTripletMarginLoss, self).__init__()
        self.triplet_margin_loss = ops.TripletMarginLoss(p, swap,eps, reduction)
    # 算子的执行调用
    def construct(self, anchor, positive, negative, margin):
        return self.triplet_margin_loss(anchor, positive, negative, margin);


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_triplet_margin_loss_basic():
    for mode in [context.PYNATIVE_MODE, context.GRAPH_MODE]:
        context.set_context(mode=mode, device_target="GPU")
        for dim in range(2, 8):# 即[2,8)
            
            reduction_num = np.random.randint(0,3)# 生成[0,3)之间的随机整数
            swap_num = np.random.randint(0,2)

            shape = np.random.randint(1, 5, size=dim)# 生成dim维度的shape，各个维度的size在1~10之间。
            anchor_array = np.random.randn(reduce(lambda x, y: x * y, shape)).astype(np.float32)# 先随机生成需要的所有数，然后再reshape得到最终输入
            anchor_array = anchor_array.reshape(shape)
            
            positive_array = np.random.randn(reduce(lambda x, y: x * y, shape)).astype(np.float32)
            positive_array = positive_array.reshape(shape)

            negative_array = np.random.randn(reduce(lambda x, y: x * y, shape)).astype(np.float32)
            negative_array = negative_array.reshape(shape)

            p = np.random.randint(1,11)# 生成[1,11)之间的随机整数
            margin = float(2.5)
            swap = swap_lsit[swap_num]
            reduction = reduction_list[reduction_num]
            eps = 3e-6

            torch_anchor = torch.tensor(anchor_array)
            torch_positive = torch.tensor(positive_array)
            torch_negative = torch.tensor(negative_array)
            torch_loss = torch.nn.TripletMarginLoss(p=p,swap=swap,margin=margin,reduction=reduction,eps=eps)
            expect = torch_loss(torch_anchor, torch_positive, torch_negative)

            anchor = Tensor(anchor_array)
            positive = Tensor(positive_array)
            negative = Tensor(negative_array)
            mind_margin = Tensor(margin)
            TripletMarginLoss = NetTripletMarginLoss(p=p,swap=swap,reduction=reduction,eps=eps)
            output = TripletMarginLoss(anchor, positive,negative,mind_margin)


            assert np.allclose(output.asnumpy(),expect.numpy(), rtol=0, atol=float_bound, equal_nan=False)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_triplet_margin_loss_basic_broadcast():
    for mode in [context.PYNATIVE_MODE, context.GRAPH_MODE]:
        context.set_context(mode=mode, device_target="GPU")
        
                # shape:4,3
        anchor_array = np.random.randn(1,4,5).astype(np.float32)
        # shape:1,3
        positive_array = np.random.randn(3,1,5).astype(np.float32)
        # shape:4,3
        negative_array = np.random.randn(3,4,1).astype(np.float32)
        margin = float(1.0)
        anchor = Tensor(anchor_array)
        positive = Tensor(positive_array)
        negative = Tensor(negative_array)
        mind_margin = Tensor(margin)
        TripletMarginLoss = NetTripletMarginLoss(reduction="none")
        output = TripletMarginLoss(anchor, positive,negative,mind_margin)

        
        torch_anchor = torch.tensor(anchor_array)
        torch_positive = torch.tensor(positive_array)
        torch_negative = torch.tensor(negative_array)
        torch_loss = torch.nn.TripletMarginLoss(margin=margin,reduction="none")
        expect = torch_loss(torch_anchor, torch_positive, torch_negative)
        print(output.asnumpy())
        print(expect.numpy())
        assert np.allclose(output.asnumpy(),expect.numpy(), rtol=0, atol=float_bound, equal_nan=False)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_triplet_margin_loss_int():
    for mode in [context.PYNATIVE_MODE, context.GRAPH_MODE]:
        context.set_context(mode=mode, device_target="GPU")
        for dim in range(2, 8):# 即[2,8)
            
            reduction_num = np.random.randint(0,3)# 生成[0,3)之间的随机整数
            swap_num = np.random.randint(0,2)

            shape = np.random.randint(1, 5, size=dim)# 生成dim维度的shape，各个维度的size在1~10之间。
            anchor_array = np.random.randn(reduce(lambda x, y: x * y, shape)).astype(np.int8)# 先随机生成需要的所有数，然后再reshape得到最终输入
            anchor_array = anchor_array.reshape(shape)
            
            positive_array = np.random.randn(reduce(lambda x, y: x * y, shape)).astype(np.int8)
            positive_array = positive_array.reshape(shape)

            negative_array = np.random.randn(reduce(lambda x, y: x * y, shape)).astype(np.int8)
            negative_array = negative_array.reshape(shape)

            p = np.random.randint(1,11)# 生成[1,11)之间的随机整数
            margin = float(2.5)
            swap = swap_lsit[swap_num]
            reduction = reduction_list[reduction_num]
            eps = 3e-6

            torch_anchor = torch.tensor(anchor_array)
            torch_positive = torch.tensor(positive_array)
            torch_negative = torch.tensor(negative_array)
            torch_loss = torch.nn.TripletMarginLoss(p=p,swap=swap,margin=margin,reduction=reduction,eps=eps)
            expect = torch_loss(torch_anchor, torch_positive, torch_negative)

            anchor = Tensor(anchor_array)
            positive = Tensor(positive_array)
            negative = Tensor(negative_array)
            mind_margin = Tensor(margin)
            TripletMarginLoss = NetTripletMarginLoss(p=p,swap=swap,reduction=reduction,eps=eps)
            output = TripletMarginLoss(anchor, positive,negative,mind_margin)



            assert np.allclose(output.asnumpy(),expect.numpy(), rtol=0, atol=float_bound, equal_nan=False)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_triplet_margin_loss_complex():
    for mode in [context.PYNATIVE_MODE, context.GRAPH_MODE]:
        context.set_context(mode=mode, device_target="GPU")
        for dim in range(2, 8):
            reduction_num = np.random.randint(0,3)# 生成[0,3)之间的随机整数
            swap_num = np.random.randint(0,2)

            shape = np.random.randint(1, 5, size=dim)# 生成dim维度的shape，各个维度的size在1~10之间。
            anchor_array = np.random.randn(reduce(lambda x, y: x * y, shape)).astype(np.complex128)# 先随机生成需要的所有数，然后再reshape得到最终输入
            anchor_array = anchor_array.reshape(shape)
            
            positive_array = np.random.randn(reduce(lambda x, y: x * y, shape)).astype(np.complex128)
            positive_array = positive_array.reshape(shape)

            negative_array = np.random.randn(reduce(lambda x, y: x * y, shape)).astype(np.complex128)
            negative_array = negative_array.reshape(shape)

            p = np.random.randint(1,11)# 生成[1,11)之间的随机整数
            margin = float(2.5)
            swap = swap_lsit[swap_num]
            reduction = reduction_list[reduction_num]
            eps = 3e-6


            torch_anchor = torch.tensor(anchor_array)
            torch_positive = torch.tensor(positive_array)
            torch_negative = torch.tensor(negative_array)
            torch_loss = torch.nn.TripletMarginLoss(p=p, swap=swap, margin=margin, reduction=reduction, eps=eps)
            expect = torch_loss(torch_anchor, torch_positive, torch_negative)

            anchor = Tensor(anchor_array)
            positive = Tensor(positive_array)
            negative = Tensor(negative_array)
            mind_margin = Tensor(margin)
            TripletMarginLoss = NetTripletMarginLoss(p=p, swap=swap, reduction=reduction, eps=eps)
            output = TripletMarginLoss(anchor, positive,negative,mind_margin)


            assert np.allclose(output.asnumpy(),expect.numpy(), rtol=0, atol=double_bound, equal_nan=False)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_triplet_margin_loss_basic_double():
    for mode in [context.PYNATIVE_MODE, context.GRAPH_MODE]:
        context.set_context(mode=mode, device_target="GPU")
        for dim in range(2, 8):# 即[2,8)
            
            reduction_num = np.random.randint(0,3)# 生成[0,3)之间的随机整数
            swap_num = np.random.randint(0,2)

            shape = np.random.randint(1, 5, size=dim)# 生成dim维度的shape，各个维度的size在1~10之间。
            anchor_array = np.random.randn(reduce(lambda x, y: x * y, shape)).astype(np.float32)# 先随机生成需要的所有数，然后再reshape得到最终输入
            anchor_array = anchor_array.reshape(shape)
            
            positive_array = np.random.randn(reduce(lambda x, y: x * y, shape)).astype(np.float32)
            positive_array = positive_array.reshape(shape)

            negative_array = np.random.randn(reduce(lambda x, y: x * y, shape)).astype(np.float32)
            negative_array = negative_array.reshape(shape)

            p = np.random.randint(1,11)# 生成[1,11)之间的随机整数
            margin = np.float64(2.5)
            swap = swap_lsit[swap_num]
            reduction = reduction_list[reduction_num]
            eps = 3e-6

            torch_anchor = torch.tensor(anchor_array)
            torch_positive = torch.tensor(positive_array)
            torch_negative = torch.tensor(negative_array)
            torch_loss = torch.nn.TripletMarginLoss(p=p,swap=swap,margin=margin,reduction=reduction,eps=eps)
            expect = torch_loss(torch_anchor, torch_positive, torch_negative)

            anchor = Tensor(anchor_array)
            positive = Tensor(positive_array)
            negative = Tensor(negative_array)
            mind_margin = Tensor(margin)
            TripletMarginLoss = NetTripletMarginLoss(p=p,swap=swap,reduction=reduction,eps=eps)
            output = TripletMarginLoss(anchor, positive,negative,mind_margin)


            assert np.allclose(output.asnumpy(),expect.numpy(), rtol=0, atol=float_bound, equal_nan=False)
