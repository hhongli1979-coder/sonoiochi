import numpy as np
import pytest

import mindspore as ms
import mindspore.nn as nn
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.ops.operations import _inner_ops

ms.context.set_context(mode=ms.context.GRAPH_MODE, device_target="CPU")

_pool_cell = C.MultitypeFuncGraph("pool_cell")
reshape_op = P.Reshape()
slice_op = P.Slice()
reduce_mean = P.ReduceMean(keep_dims=True)
tile = P.Tile()


@_pool_cell.register("Tensor", "Tensor")
def tensor_pool_cell(inputs, length_map):
    length_map = reshape_op(length_map, (-1,))
    begin = length_map[0:2]
    size = length_map[2:4]
    multiple = length_map[4:]
    cell_tensor = slice_op(inputs, begin, size)
    reduce_res = reduce_mean(cell_tensor, 0)
    tmp_tile = tile(reduce_res, multiple)
    return tmp_tile


class PoolingCellByOpsAssemble(nn.Cell):
    def __init__(self):
        super().__init__()
        self.concat = P.Concat(axis=0)
        self.hyper_map = C.HyperMap()
        self.slice = P.Slice()
        self.reshape = P.Reshape()
        self.split_op = P.Split(0, 82)
        self.pooling_cell = _inner_ops.PoolAndTile(drop_last=False)

    def construct(self, inputs, length_map, outputs_shape):
        inputs_shape, map_shape = P.Shape()(inputs), P.Shape()(length_map)
        split_op = P.Split(0, map_shape[0])
        length_maps = split_op(length_map)
        c_mean = self.hyper_map(F.partial(_pool_cell, inputs), length_maps)
        c_mean = self.concat(c_mean)
        c_mean = self.reshape(c_mean, (-1, inputs_shape[-1]))
        c_mean = self.slice(c_mean, (0, 0), outputs_shape)
        return c_mean


class PoolingCell(nn.Cell):
    def __init__(self):
        super().__init__()
        self.pooling_cell = _inner_ops.PoolAndTile(drop_last=False)

    def construct(self, inputs, length_map, outputs_shape):
        ret = self.pooling_cell(inputs, length_map, outputs_shape)
        return ret


class GradCell(nn.Cell):
    def __init__(self, forward):
        super(GradCell, self).__init__()
        self.forward = forward
        self.grad_all = C.GradOperation()

    def construct(self, inputs, length_map, outputs):
        return self.grad_all(self.forward)(inputs, length_map, outputs)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_pooling_cell_grad():
    """
    Feature: test PoolingCellGrad op.
    Description: test PoolingCellGrad compute result.
    Expectation: the computed grad value is same as the exception.
    """
    inputs = np.random.randn(568, 43).astype(np.float32)
    length_map = np.array([[0, 0, 1, 43, 120, 1],
                           [1, 0, 7, 43, 120, 1],
                           [8, 0, 7, 43, 120, 1],
                           [15, 0, 7, 43, 90, 1],
                           [22, 0, 1, 43, 120, 1],
                           [23, 0, 7, 43, 120, 1],
                           [30, 0, 1, 43, 120, 1],
                           [31, 0, 7, 43, 91, 1],
                           [38, 0, 7, 43, 91, 1],
                           [45, 0, 7, 43, 120, 1],
                           [52, 0, 1, 43, 90, 1],
                           [53, 0, 1, 43, 120, 1],
                           [54, 0, 7, 43, 120, 1],
                           [61, 0, 1, 43, 120, 1],
                           [62, 0, 7, 43, 92, 1],
                           [69, 0, 1, 43, 120, 1],
                           [70, 0, 1, 43, 120, 1],
                           [71, 0, 1, 43, 90, 1],
                           [72, 0, 7, 43, 90, 1],
                           [79, 0, 7, 43, 120, 1],
                           [86, 0, 7, 43, 120, 1],
                           [93, 0, 7, 43, 120, 1],
                           [100, 0, 1, 43, 120, 1],
                           [101, 0, 1, 43, 92, 1],
                           [102, 0, 7, 43, 120, 1],
                           [109, 0, 7, 43, 120, 1],
                           [116, 0, 7, 43, 92, 1],
                           [123, 0, 7, 43, 120, 1],
                           [130, 0, 7, 43, 120, 1],
                           [137, 0, 7, 43, 120, 1],
                           [144, 0, 7, 43, 120, 1],
                           [151, 0, 7, 43, 120, 1],
                           [158, 0, 7, 43, 120, 1],
                           [165, 0, 1, 43, 120, 1],
                           [166, 0, 7, 43, 120, 1],
                           [173, 0, 1, 43, 120, 1],
                           [174, 0, 7, 43, 120, 1],
                           [181, 0, 7, 43, 120, 1],
                           [188, 0, 7, 43, 120, 1],
                           [195, 0, 1, 43, 91, 1],
                           [196, 0, 1, 43, 91, 1],
                           [197, 0, 1, 43, 120, 1],
                           [198, 0, 7, 43, 120, 1],
                           [205, 0, 1, 43, 92, 1],
                           [206, 0, 7, 43, 120, 1],
                           [213, 0, 7, 43, 90, 1],
                           [220, 0, 7, 43, 90, 1],
                           [227, 0, 6, 43, 90, 1],
                           [233, 0, 7, 43, 91, 1],
                           [240, 0, 7, 43, 120, 1],
                           [247, 0, 7, 43, 120, 1],
                           [254, 0, 1, 43, 91, 1],
                           [255, 0, 7, 43, 90, 1],
                           [262, 0, 1, 43, 120, 1],
                           [263, 0, 7, 43, 120, 1],
                           [270, 0, 7, 43, 120, 1],
                           [277, 0, 7, 43, 120, 1],
                           [284, 0, 1, 43, 92, 1],
                           [285, 0, 7, 43, 120, 1],
                           [292, 0, 6, 43, 92, 1],
                           [298, 0, 1, 43, 120, 1],
                           [299, 0, 7, 43, 92, 1],
                           [306, 0, 1, 43, 120, 1],
                           [307, 0, 7, 43, 94, 1],
                           [314, 0, 7, 43, 120, 1],
                           [321, 0, 1, 43, 120, 1],
                           [322, 0, 7, 43, 120, 1],
                           [329, 0, 7, 43, 92, 1],
                           [336, 0, 1, 43, 120, 1],
                           [337, 0, 7, 43, 82, 1],
                           [344, 0, 1, 43, 120, 1],
                           [345, 0, 7, 43, 120, 1],
                           [352, 0, 1, 43, 90, 1],
                           [353, 0, 7, 43, 91, 1],
                           [360, 0, 1, 43, 120, 1],
                           [361, 0, 7, 43, 120, 1],
                           [368, 0, 7, 43, 120, 1],
                           [375, 0, 1, 43, 120, 1],
                           [376, 0, 7, 43, 120, 1],
                           [383, 0, 7, 43, 93, 1],
                           [390, 0, 1, 43, 90, 1],
                           [391, 0, 177, 43, 819, 1]]).astype(np.int64)
    pooling_cell_by_ops_assemble = PoolingCellByOpsAssemble()
    pooling_cell = PoolingCell()
    grad_cell_by_ops_assemble = GradCell(forward=pooling_cell_by_ops_assemble)
    grad_cell = GradCell(forward=pooling_cell)
    outputs_shape = (9721, 43)

    out_by_ops_assemble = pooling_cell_by_ops_assemble(ms.Tensor(inputs), ms.Tensor(length_map), outputs_shape)
    out = pooling_cell(ms.Tensor(inputs), ms.Tensor(length_map), outputs_shape)
    assert np.all(np.abs(out_by_ops_assemble.asnumpy()[:-819] - out.asnumpy()[:-819]) < 0.0001)

    grad_by_ops_assemble = grad_cell_by_ops_assemble(ms.Tensor(inputs), ms.Tensor(length_map), outputs_shape)
    grad = grad_cell(ms.Tensor(inputs), ms.Tensor(length_map), outputs_shape)
    assert np.all(np.abs(grad_by_ops_assemble.asnumpy()[:391] - grad.asnumpy()[:391]) < 0.0001)
