# Copyright 2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
from functools import reduce
import numpy as np
import pytest
import mindspore.ops.operations as P
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor

context.set_context(mode=context.GRAPH_MODE, device_target='CPU')


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_avgpool_k2s1pv():
    x = np.arange(1 * 1 * 6 * 6).reshape((1, 1, 6, 6)).astype(np.float32)
    net = nn.AvgPool2d(kernel_size=2, stride=1, pad_mode='valid')
    out = net(Tensor(x))
    print(out)
    expect_result = np.array(
        [[[[3.5, 4.5, 5.5, 6.5, 7.5],
           [9.5, 10.5, 11.5, 12.5, 13.5],
           [15.5, 16.5, 17.5, 18.5, 19.5],
           [21.5, 22.5, 23.5, 24.5, 25.5],
           [27.5, 28.5, 29.5, 30.5, 31.5]]]]
    )
    assert np.allclose(out.asnumpy(), expect_result)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_avgpool_k2s2pv():
    x = np.arange(1 * 1 * 6 * 6).reshape((1, 1, 6, 6)).astype(np.float32)
    net = nn.AvgPool2d(kernel_size=2, stride=2, pad_mode='valid')
    out = net(Tensor(x))
    print(out)
    expect_result = np.array(
        [[[[3.5, 5.5, 7.5],
           [15.5, 17.5, 19.5],
           [27.5, 29.5, 31.5]]]]
    )
    assert np.allclose(out.asnumpy(), expect_result)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_avgpool_k3s2pv():
    x = np.arange(1 * 1 * 6 * 6).reshape((1, 1, 6, 6)).astype(np.float32)
    net = nn.AvgPool2d(kernel_size=3, stride=2, pad_mode='valid')
    out = net(Tensor(x))
    print(out)
    expect_result = np.array(
        [[[[7., 9.],
           [19., 21.]]]]
    )
    assert np.allclose(out.asnumpy(), expect_result)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_avgpool_k3s2ps():
    x = np.arange(1 * 1 * 6 * 6).reshape((1, 1, 6, 6)).astype(np.float32)
    net = nn.AvgPool2d(kernel_size=3, stride=2, pad_mode='same')
    out = net(Tensor(x))
    print(out)
    expect_result = np.array(
        [[[[7., 9., 10.5],
           [19., 21., 22.5],
           [28., 30., 31.5]]]]
    )
    assert np.allclose(out.asnumpy(), expect_result)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_avg_pool3d_1():
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    x_shape = (2, 3, 2, 3, 4)
    kernel_size = (2, 2, 3)
    strides = 1
    pad_mode = 'VALID'
    x_val = np.arange(reduce(lambda x, y: x * y, x_shape))
    x_ms = Tensor(x_val).reshape(x_shape).astype(np.float32)
    output_ms = P.AvgPool3D(kernel_size=kernel_size, strides=strides, pad_mode=pad_mode)(x_ms)
    expert_result = (np.array([[[[[9, 10],
                                  [13, 14]]],
                                [[[33, 34],
                                  [37, 38]]],
                                [[[57, 58],
                                  [61, 62]]]],
                               [[[[81, 82],
                                  [85, 86]]],
                                [[[105, 106],
                                  [109, 110]]],
                                [[[129, 130],
                                  [133, 134]]]]]))
    assert (output_ms.asnumpy() == expert_result).all()


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_avg_pool3d_2():
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    x_shape = (2, 3, 2, 3, 4)
    kernel_size = 2
    strides = 1
    pad_mode = 'VALID'
    x_val = np.arange(reduce(lambda x, y: x * y, x_shape))
    x_ms = Tensor(x_val).reshape(x_shape).astype(np.float32)
    output_ms = P.AvgPool3D(kernel_size=kernel_size, strides=strides, pad_mode=pad_mode)(x_ms)
    expert_result = (np.array([[[[[8.5, 9.5, 10.5],
                                  [12.5, 13.5, 14.5]]],
                                [[[32.5, 33.5, 34.5],
                                  [36.5, 37.5, 38.5]]],
                                [[[56.5, 57.5, 58.5],
                                  [60.5, 61.5, 62.5]]]],
                               [[[[80.5, 81.5, 82.5],
                                  [84.5, 85.5, 86.5]]],
                                [[[104.5, 105.5, 106.5],
                                  [108.5, 109.5, 110.5]]],
                                [[[128.5, 129.5, 130.5],
                                  [132.5, 133.5, 134.5]]]]]))
    assert (output_ms.asnumpy() == expert_result).all()


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_avg_pool3d_3():
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    x_shape = (2, 3, 2, 3, 4)
    kernel_size = 2
    strides = 3
    pad_mode = 'VALID'
    x_val = np.arange(reduce(lambda x, y: x * y, x_shape))
    x_ms = Tensor(x_val).reshape(x_shape).astype(np.float32)
    output_ms = P.AvgPool3D(kernel_size=kernel_size, strides=strides, pad_mode=pad_mode)(x_ms)
    expert_result = (np.array([[[[[8.5]]],
                                [[[32.5]]],
                                [[[56.5]]]],
                               [[[[80.5]]],
                                [[[104.5]]],
                                [[[128.5]]]]]))
    assert (output_ms.asnumpy() == expert_result).all()


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_avg_pool3d_4():
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    x_shape = (2, 3, 2, 3, 4)
    kernel_size = (2, 2, 3)
    strides = 1
    pad_mode = 'SAME'
    x_val = np.arange(reduce(lambda x, y: x * y, x_shape))
    x_ms = Tensor(x_val).reshape(x_shape).astype(np.float32)
    output_ms = P.AvgPool3D(kernel_size=kernel_size, strides=strides, pad_mode=pad_mode)(x_ms)
    expert_result = (np.array([[[[[8.5, 9, 10, 10.5],
                                  [12.5, 13, 14, 14.5],
                                  [14.5, 15, 16, 16.5]],
                                 [[14.5, 15, 16, 16.5],
                                  [18.5, 19, 20, 20.5],
                                  [20.5, 21, 22, 22.5]]],
                                [[[32.5, 33, 34, 34.5],
                                  [36.5, 37, 38, 38.5],
                                  [38.5, 39, 40, 40.5]],
                                 [[38.5, 39, 40, 40.5],
                                  [42.5, 43, 44, 44.5],
                                  [44.5, 45, 46, 46.5]]],
                                [[[56.5, 57, 58, 58.5],
                                  [60.5, 61, 62, 62.5],
                                  [62.5, 63, 64, 64.5]],
                                 [[62.5, 63, 64, 64.5],
                                  [66.5, 67, 68, 68.5],
                                  [68.5, 69, 70, 70.5]]]],
                               [[[[80.5, 81, 82, 82.5],
                                  [84.5, 85, 86, 86.5],
                                  [86.5, 87, 88, 88.5]],
                                 [[86.5, 87, 88, 88.5],
                                  [90.5, 91, 92, 92.5],
                                  [92.5, 93, 94, 94.5]]],
                                [[[104.5, 105, 106, 106.5],
                                  [108.5, 109, 110, 110.5],
                                  [110.5, 111, 112, 112.5]],
                                 [[110.5, 111, 112, 112.5],
                                  [114.5, 115, 116, 116.5],
                                  [116.5, 117, 118, 118.5]]],
                                [[[128.5, 129, 130, 130.5],
                                  [132.5, 133, 134, 134.5],
                                  [134.5, 135, 136, 136.5]],
                                 [[134.5, 135, 136, 136.5],
                                  [138.5, 139, 140, 140.5],
                                  [140.5, 141, 142, 142.5]]]]]))
    assert (output_ms.asnumpy() == expert_result).all()


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_avg_pool3d_5():
    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    x_shape = (2, 3, 2, 3, 4)
    kernel_size = (2, 2, 3)
    strides = 1
    pad_mode = 'SAME'
    x_val = np.arange(reduce(lambda x, y: x * y, x_shape))
    x_ms = Tensor(x_val).reshape(x_shape).astype(np.float32)
    output_ms = P.AvgPool3D(kernel_size=kernel_size, strides=strides, pad_mode=pad_mode)(x_ms)
    expert_result = (np.array([[[[[8.5, 9, 10, 10.5],
                                  [12.5, 13, 14, 14.5],
                                  [14.5, 15, 16, 16.5]],
                                 [[14.5, 15, 16, 16.5],
                                  [18.5, 19, 20, 20.5],
                                  [20.5, 21, 22, 22.5]]],
                                [[[32.5, 33, 34, 34.5],
                                  [36.5, 37, 38, 38.5],
                                  [38.5, 39, 40, 40.5]],
                                 [[38.5, 39, 40, 40.5],
                                  [42.5, 43, 44, 44.5],
                                  [44.5, 45, 46, 46.5]]],
                                [[[56.5, 57, 58, 58.5],
                                  [60.5, 61, 62, 62.5],
                                  [62.5, 63, 64, 64.5]],
                                 [[62.5, 63, 64, 64.5],
                                  [66.5, 67, 68, 68.5],
                                  [68.5, 69, 70, 70.5]]]],
                               [[[[80.5, 81, 82, 82.5],
                                  [84.5, 85, 86, 86.5],
                                  [86.5, 87, 88, 88.5]],
                                 [[86.5, 87, 88, 88.5],
                                  [90.5, 91, 92, 92.5],
                                  [92.5, 93, 94, 94.5]]],
                                [[[104.5, 105, 106, 106.5],
                                  [108.5, 109, 110, 110.5],
                                  [110.5, 111, 112, 112.5]],
                                 [[110.5, 111, 112, 112.5],
                                  [114.5, 115, 116, 116.5],
                                  [116.5, 117, 118, 118.5]]],
                                [[[128.5, 129, 130, 130.5],
                                  [132.5, 133, 134, 134.5],
                                  [134.5, 135, 136, 136.5]],
                                 [[134.5, 135, 136, 136.5],
                                  [138.5, 139, 140, 140.5],
                                  [140.5, 141, 142, 142.5]]]]]))
    assert (output_ms.asnumpy() == expert_result).all()


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_avg_pool3d_6():
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    x_shape = (2, 3, 4, 5, 6)
    kernel_size = 3
    strides = 2
    pad_mode = 'PAD'
    pad = 0
    ceil_mode = True
    count_include_pad = False
    divisor_override = 0
    x_val = np.arange(reduce(lambda x, y: x * y, x_shape))
    x_ms = Tensor(x_val).reshape(x_shape).astype(np.float32)
    avg_pool_3d = P.AvgPool3D(kernel_size=kernel_size, strides=strides, pad_mode=pad_mode,
                              pad=pad, ceil_mode=ceil_mode, count_include_pad=count_include_pad,
                              divisor_override=divisor_override)
    output_ms = avg_pool_3d(x_ms)
    expert_result = (np.array([[[[[37.0000, 39.0000, 40.5000],
                                  [49.0000, 51.0000, 52.5000]],
                                 [[82.0000, 84.0000, 85.5000],
                                  [94.0000, 96.0000, 97.5000]]],
                                [[[157.0000, 159.0000, 160.5000],
                                  [169.0000, 171.0000, 172.5000]],
                                 [[202.0000, 204.0000, 205.5000],
                                  [214.0000, 216.0000, 217.5000]]],
                                [[[277.0000, 279.0000, 280.5000],
                                  [289.0000, 291.0000, 292.5000]],
                                 [[322.0000, 324.0000, 325.5000],
                                  [334.0000, 336.0000, 337.5000]]]],
                               [[[[397.0000, 399.0000, 400.5000],
                                  [409.0000, 411.0000, 412.5000]],
                                 [[442.0000, 444.0000, 445.5000],
                                  [454.0000, 456.0000, 457.5000]]],
                                [[[517.0000, 519.0000, 520.5000],
                                  [529.0000, 531.0000, 532.5000]],
                                 [[562.0000, 564.0000, 565.5000],
                                  [574.0000, 576.0000, 577.5000]]],
                                [[[637.0000, 639.0000, 640.5000],
                                  [649.0000, 651.0000, 652.5000]],
                                 [[682.0000, 684.0000, 685.5000],
                                  [694.0000, 696.0000, 697.5000]]]]]))
    assert (output_ms.asnumpy() == expert_result).all()


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_avg_pool3d_7():
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    x_shape = (2, 3, 4, 5, 6)
    kernel_size = 3
    strides = 2
    pad_mode = 'PAD'
    pad = 1
    ceil_mode = False
    count_include_pad = True
    divisor_override = 0
    x_val = np.arange(reduce(lambda x, y: x * y, x_shape))
    x_ms = Tensor(x_val).reshape(x_shape).astype(np.float32)
    avg_pool_3d = P.AvgPool3D(kernel_size=kernel_size, strides=strides, pad_mode=pad_mode,
                              pad=pad, ceil_mode=ceil_mode, count_include_pad=count_include_pad,
                              divisor_override=divisor_override)
    output_ms = avg_pool_3d(x_ms)
    expert_result = (np.array([[[[[5.4815, 8.8889, 9.7778],
                                  [12.2222, 19.3333, 20.6667],
                                  [10.8148, 16.8889, 17.7778]],
                                 [[28.2222, 43.3333, 44.6667],
                                  [48.3333, 74.0000, 76.0000],
                                  [36.2222, 55.3333, 56.6667]]],
                                [[[41.0370, 62.2222, 63.1111],
                                  [65.5556, 99.3333, 100.6667],
                                  [46.3704, 70.2222, 71.1111]],
                                 [[81.5556, 123.3333, 124.6667],
                                  [128.3333, 194.0000, 196.0000],
                                  [89.5556, 135.3333, 136.6667]]],
                                [[[76.5926, 115.5556, 116.4444],
                                  [118.8889, 179.3333, 180.6667],
                                  [81.9259, 123.5556, 124.4444]],
                                 [[134.8889, 203.3333, 204.6667],
                                  [208.3333, 314.0000, 316.0000],
                                  [142.8889, 215.3333, 216.6667]]]],
                               [[[[112.1481, 168.8889, 169.7778],
                                  [172.2222, 259.3333, 260.6667],
                                  [117.4815, 176.8889, 177.7778]],
                                 [[188.2222, 283.3333, 284.6667],
                                  [288.3333, 434.0000, 436.0000],
                                  [196.2222, 295.3333, 296.6667]]],
                                [[[147.7037, 222.2222, 223.1111],
                                  [225.5556, 339.3333, 340.6667],
                                  [153.0370, 230.2222, 231.1111]],
                                 [[241.5556, 363.3333, 364.6667],
                                  [368.3333, 554.0000, 556.0000],
                                  [249.5556, 375.3333, 376.6667]]],
                                [[[183.2593, 275.5555, 276.4445],
                                  [278.8889, 419.3333, 420.6667],
                                  [188.5926, 283.5555, 284.4445]],
                                 [[294.8889, 443.3333, 444.6667],
                                  [448.3333, 674.0000, 676.0000],
                                  [302.8889, 455.3333, 456.6667]]]]]))
    assert np.allclose(output_ms.asnumpy(), expert_result)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_avg_pool3d_8():
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    x_shape = (2, 3, 4, 5, 6)
    kernel_size = 3
    strides = 2
    pad_mode = 'PAD'
    pad = 1
    ceil_mode = False
    count_include_pad = False
    divisor_override = 20
    x_val = np.arange(reduce(lambda x, y: x * y, x_shape))
    x_ms = Tensor(x_val).reshape(x_shape).astype(np.float32)
    avg_pool_3d = P.AvgPool3D(kernel_size=kernel_size, strides=strides, pad_mode=pad_mode,
                              pad=pad, ceil_mode=ceil_mode, count_include_pad=count_include_pad,
                              divisor_override=divisor_override)
    output_ms = avg_pool_3d(x_ms)
    expert_result = (np.array([[[[[7.4000, 12.0000, 13.2000],
                                  [16.5000, 26.1000, 27.9000],
                                  [14.6000, 22.8000, 24.0000]],
                                 [[38.1000, 58.5000, 60.3000],
                                  [65.2500, 99.9000, 102.6000],
                                  [48.9000, 74.7000, 76.5000]]],
                                [[[55.4000, 84.0000, 85.2000],
                                  [88.5000, 134.1000, 135.9000],
                                  [62.6000, 94.8000, 96.0000]],
                                 [[110.1000, 166.5000, 168.3000],
                                  [173.2500, 261.9000, 264.6000],
                                  [120.9000, 182.7000, 184.5000]]],
                                [[[103.4000, 156.0000, 157.2000],
                                  [160.5000, 242.1000, 243.9000],
                                  [110.6000, 166.8000, 168.0000]],
                                 [[182.1000, 274.5000, 276.3000],
                                  [281.2500, 423.9000, 426.6000],
                                  [192.9000, 290.7000, 292.5000]]]],
                               [[[[151.4000, 228.0000, 229.2000],
                                  [232.5000, 350.1000, 351.9000],
                                  [158.6000, 238.8000, 240.0000]],
                                 [[254.1000, 382.5000, 384.3000],
                                  [389.2500, 585.9000, 588.6000],
                                  [264.9000, 398.7000, 400.5000]]],
                                [[[199.4000, 300.0000, 301.2000],
                                  [304.5000, 458.1000, 459.9000],
                                  [206.6000, 310.8000, 312.0000]],
                                 [[326.1000, 490.5000, 492.3000],
                                  [497.2500, 747.9000, 750.6000],
                                  [336.9000, 506.7000, 508.5000]]],
                                [[[247.4000, 372.0000, 373.2000],
                                  [376.5000, 566.1000, 567.9000],
                                  [254.6000, 382.8000, 384.0000]],
                                 [[398.1000, 598.5000, 600.3000],
                                  [605.2500, 909.9000, 912.6000],
                                  [408.9000, 614.7000, 616.5000]]]]]))
    assert np.allclose(output_ms.asnumpy(), expert_result)


if __name__ == '__main__':
    test_avgpool_k2s1pv()
    test_avgpool_k2s2pv()
    test_avgpool_k3s2pv()
    test_avgpool_k3s2ps()
    test_avg_pool3d_6()
    test_avg_pool3d_7()
    test_avg_pool3d_8()
