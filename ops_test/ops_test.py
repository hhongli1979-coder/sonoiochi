import mindspore as ms
from mindspore import Tensor, context
import numpy as np
import pytest


def run_check(device):
    return ms.context.get_context('device_target') == device


@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
@pytest.mark.parametrize("device", ["Ascend", "GPU", "CPU"])
def test_tensor_flip(mode, device):
    if device == "Ascend" and not run_check("Ascend"):
        pytest.skip("Skipping Ascend testcase")
    elif device == "GPU" and not run_check("GPU"):
        pytest.skip("Skipping GPU testcase")

    input = Tensor(np.arange(1, 9).reshape((2, 2, 2)))
    output = input.flip((0, 2))
    expected_output = Tensor([[[6, 5], [8, 7]], [[2, 1], [4, 3]]])
    assert np.allclose(output.asnumpy(), expected_output.asnumpy()), "Unexpected output values: Tensor.flip"


@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
@pytest.mark.parametrize("device", ["Ascend", "GPU", "CPU"])
def test_tensor_floor(mode, device):
    if device == "Ascend" and not run_check("Ascend"):
        pytest.skip("Skipping Ascend testcase")
    elif device == "GPU" and not run_check("GPU"):
        pytest.skip("Skipping GPU testcase")

    input = Tensor(np.array([1.1, 2.5, -1.5]), ms.float32)
    output = input.floor()
    expected_output = Tensor(np.array([1., 2., -2.]), ms.float32)
    assert np.allclose(output.asnumpy(), expected_output.asnumpy()), "Unexpected output values: Tensor.floor"


@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
@pytest.mark.parametrize("device", ["Ascend", "GPU", "CPU"])
def test_tensor_greater(mode, device):
    if device == "Ascend" and not run_check("Ascend"):
        pytest.skip("Skipping Ascend testcase")
    elif device == "GPU" and not run_check("GPU"):
        pytest.skip("Skipping GPU testcase")

    input = Tensor(np.array([1, 2, 3]), ms.int32)
    other = Tensor(np.array([1, 1, 4]), ms.int32)
    output = input.greater(other)
    expected_output = Tensor(np.array([False, True, False]), ms.bool_)
    assert np.allclose(output.asnumpy(), expected_output.asnumpy()), "Unexpected output values: Tensor.greater"


@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
@pytest.mark.parametrize("device", ["Ascend", "GPU", "CPU"])
def test_tensor_greater_equal(mode, device):
    if device == "Ascend" and not run_check("Ascend"):
        pytest.skip("Skipping Ascend testcase")
    elif device == "GPU" and not run_check("GPU"):
        pytest.skip("Skipping GPU testcase")

    input = Tensor(np.array([1, 2, 3]), ms.int32)
    other = Tensor(np.array([1, 1, 4]), ms.int32)
    output = input.greater_equal(other)
    expected_output = Tensor(np.array([True, True, False]), ms.bool_)
    assert np.allclose(output.asnumpy(), expected_output.asnumpy()), "Unexpected output values: Tensor.greater_equal"


@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
@pytest.mark.parametrize("device", ["Ascend", "GPU", "CPU"])
def test_tensor_gt(mode, device):
    if device == "Ascend" and not run_check("Ascend"):
        pytest.skip("Skipping Ascend testcase")
    elif device == "GPU" and not run_check("GPU"):
        pytest.skip("Skipping GPU testcase")

    input = Tensor(np.array([1, 2, 3]), ms.int32)
    other = Tensor(np.array([1, 1, 4]), ms.int32)
    output = input > other
    expected_output = Tensor(np.array([False, True, False]), ms.bool_)
    assert np.allclose(output.asnumpy(), expected_output.asnumpy()), "Unexpected output values: Tensor.gt"


@pytest.mark.parametrize("mode", [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
@pytest.mark.parametrize("device", ["Ascend", "GPU", "CPU"])
def test_tensor_index_select(mode, device):
    if device == "Ascend" and not run_check("Ascend"):
        pytest.skip("Skipping Ascend testcase")
    elif device == "GPU" and not run_check("GPU"):
        pytest.skip("Skipping GPU testcase")

    input = Tensor(np.arange(16).astype(np.float32).reshape(2, 2, 4))
    index = Tensor([0, ], ms.int32)
    output = input.index_select(1, index)
    expected_output = Tensor(([[[0., 1., 2., 3.]],
                              [[8., 9., 1., 1.]]]), ms.float32)
    assert np.allclose(output.asnumpy(), expected_output.asnumpy()), "Unexpected output values: Tensor.index_select"
