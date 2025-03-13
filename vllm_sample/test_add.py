import numpy as np
import mindspore
import npu_ops
from mindspore.ops.auto_generate import MatMul
from mindspore.common.api import _pynative_executor


def random_input(shape):
    return np.random.randint(low=0, high=10, size=shape)


class DenseCell(mindspore.nn.Cell):
    def __init__(self):
        super(DenseCell, self).__init__()
        self.dense = MatMul()

    def construct(self, x, w):
        out = self.dense(x, w)
        res = mindspore.ops.ZerosLike()(out)

        _pynative_executor.sync()
        out = out.stub_sync()
        res = res.stub_sync()
        print(out)
        # return npu_ops.add_ascendc_neo(out, out, 16)
        npu_ops.add_ascendc(out, out, res, 16)
        return res


def random_input(shape, dtype=np.float16):
    return np.array(np.random.randn(*shape), dtype=dtype)


def dense_case(shape_w, shape_x):
    dense_cell = DenseCell()
    mindspore.context.set_context(
        mode=mindspore.PYNATIVE_MODE, device_target="Ascend")
    x = random_input(shape_x)
    w = random_input(shape_w)
    x_ms = mindspore.tensor(x)
    w_ms = mindspore.tensor(w)

    actual = dense_cell(x_ms, w_ms)
    print(actual.asnumpy())


if __name__ == "__main__":
    dense_case((4, 4), (4, 4))
