import numpy as np
import pytest

import mindspore
from mindspore import JitConfig


class DynamicQuantCell(mindspore.nn.Cell):
    def __init__(self):
        super(DynamicQuantCell, self).__init__()
        self.quant = mindspore.ops.auto_generate.DynamicQuantExt()

    def construct(self, x, smooth_scales=None):
        return self.quant(x, smooth_scales)


def get_expect(x, smooth_scales):
    if smooth_scales is not None:
        x = x * smooth_scales
    x = np.abs(x)
    x_max = x.max(axis=-1, keepdims=True).astype(np.float32)
    scale = x_max / 127.0
    x = x.astype(np.float32) / scale
    output = np.round(x).astype(np.int8)
    scale = np.squeeze(scale, axis=-1)

    return output, scale


@pytest.mark.parametrize('mode', ['pynative', 'GE', 'KBK'])
def test_dynamic_quant(mode):
    quant = DynamicQuantCell()

    if mode == 'pynative':
        mindspore.context.set_context(mode=mindspore.context.PYNATIVE_MODE)
    elif mode == 'GE':
        mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE)
    elif mode == 'KBK':
        mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE)
        quant.set_jit_config(JitConfig(jit_level='O0'))

    x_np = np.array([[1.0, 2.0], [3.0, 4.0]]).astype(np.float16)
    smooth_scales_np = np.array([0.2, 0.1]).astype(np.float16)
    x = mindspore.Tensor(x_np)
    smooth_scales = mindspore.Tensor(smooth_scales_np)
    output, scale = quant(x, smooth_scales)

    output_expect, scale_expect = get_expect(x_np, smooth_scales_np)

    np.testing.assert_array_equal(scale.asnumpy(), scale_expect)
    np.testing.assert_array_equal(output.asnumpy(), output_expect)
