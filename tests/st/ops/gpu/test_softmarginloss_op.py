import numpy as np
import pytest

import mindspore
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P


class Net(nn.Cell):
    def __init__(self, reduction="mean"):
        super(Net, self).__init__()
        self.softmarginloss = P.SoftMarginLoss(reduction)

    def construct(self, prediction, target):
        return self.softmarginloss(prediction, target)


def assert_func(logits, labels, expect_none, expect_mean, expect_sum, epsilon):
    loss = Net(reduction="none")
    output = loss(logits, labels)
    output = output.asnumpy()
    assert np.allclose(output, expect_none, epsilon)

    loss = Net(reduction="mean")
    output = loss(logits, labels).asnumpy()
    assert np.allclose(output, expect_mean, epsilon)

    loss = Net(reduction="sum")
    output = loss(logits, labels).asnumpy()
    assert np.allclose(output, expect_sum, epsilon)



def softmarginloss_testset():
    np_types = [np.float16, np.float32, np.float64]
    mindspore_types = [mindspore.float16, mindspore.float32, mindspore.float64]
    epsilons = [1e-3, 1e-4, 1e-5]

    for i in range(3):
        logits = Tensor(np.array([[0.3000, 0.7000, 0.4000, 0.9000],
                                  [0.5000, 0.5000, 0.5000, 0.5000]]), mindspore_types[i])
        labels = Tensor(np.array([[-1., 1., 1., -1.],
                                  [1., -1., -1., 1.]]), mindspore_types[i])

        expect_none = np.array([[0.8543552, 0.4031860, 0.5130153, 1.2411539],
                                [0.4740770, 0.9740770, 0.9740770, 0.4740770]]).astype(np_types[i])
        expect_mean = np.array(0.7385022946508065).astype(np_types[i])
        expect_sum = np.array(5.908018357206452).astype(np_types[i])

        assert_func(logits, labels, expect_none,
                    expect_mean, expect_sum, epsilons[i])


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_softmarginloss_graph():
    """
    Feature: SoftMarginLoss
    Description: Test float16,float32,float64 of input
    Expectation: The results are as expected
    """
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    softmarginloss_testset()


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_soft_margin_loss_pynative():
    """
    Feature: SoftMarginLoss
    Description: Another test float16,float32,float64 of input
    Expectation: The results are as expected
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
    softmarginloss_testset()


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_softmarginloss_graph_error():
    """
    Feature: SoftMarginLoss
    Description: Test error
    Expectation: The errors are as expected
    """
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    logits = Tensor(np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]).reshape(
        [1, 4, 4, 1]).astype(np.int64))
    labels = Tensor(
        np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1]).reshape([1, 4, 4, 1]).astype(np.int64))

    with pytest.raises(TypeError) as exec_info:
        loss = Net(reduction="none")
        loss(logits, labels)
    assert exec_info.type == TypeError
    assert (
        "For primitive[SoftMarginLoss], the input argument[labels] must be a type of { Tensor[Float16], "
        "Tensor[Float32], Tensor[Float64],}, but got Tensor[Int64].") in \
        exec_info.value.args[0]

    with pytest.raises(TypeError) as exec_info:
        loss = Net(reduction="none")
        loss(3, 1)
    assert exec_info.type == TypeError
    assert (
        "The primitive[SoftMarginLoss]'s input arguments[labels, logits] must be all tensor and those type "
        "must be same. But got input argument[labels]:Int64") in \
        exec_info.value.args[0]

    with pytest.raises(ValueError) as exec_info:
        loss = Net(reduction="test")
        loss(logits, labels)
    assert exec_info.type == ValueError
    assert (
        "For 'SoftMarginLoss', the 'reduction' must be str and must be in '['none', 'sum', 'mean']', "
        "but got 'test'.") in \
        exec_info.value.args[0]

    with pytest.raises(ValueError) as exec_info:
        loss = Net(reduction="none")
        logits = Tensor(np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]).reshape(
            [1, 4, 4, 1]).astype(np.float32))
        labels = Tensor(
            np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1]).reshape([4, 1, 4, 1]).astype(np.float32))
        loss(logits, labels)
    assert exec_info.type == ValueError
    assert (
        "For primitive[SoftMarginLoss], the logits shape: [1,4,4,1,] must be equal to [4,1,4,1,]") in \
        exec_info.value.args[0]
