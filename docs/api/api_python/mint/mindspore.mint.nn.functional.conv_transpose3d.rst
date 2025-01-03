mindspore.mint.nn.functional.conv_transpose3d
=============================================

.. py:class:: mindspore.mint.nn.functional.conv_transpose3d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1)

    将3D转置卷积运算应用于由多个输入平面组成的输入图像，有时也称为反卷积（尽管它不是实际的反卷积）。

    .. warning::
        - 该API不支持Atlas系列产品。
        - 这是一个实验性API，后续可能修改或删除。

    属性之间的限制条件：
    1. `output_padding` 必须小于 `stride` 。
    2. `output_padding` 必须小于 `dilation` 。
    3. :math:`((kH - 1) * dH - padH)` 取值区间为[0, 255]。深度（kD）和宽度（kW）维度具有相同的约束。
    4. `weight` 第一维必须等于 `in_channels`。
    5. `weight` 第一维必须能被 `groups` 整除。
    6. `weight` 第二维乘以 `groups` 必须等于 `bias` 的维度。
    7. `oD` 必须大于0，其计算结果由入参决定，公式为： :math:`oD = (iD - 1) \times sD - 2 \times padD + dD \times (kD - 1) + out\_padD + 1`。
    8. `oH` 必须大于0，其计算结果由入参决定，公式为： :math:`oH = (iH - 1) \times sH - 2 \times padH + dH \times (kH - 1) + out\_padH + 1`。
    9. `oW` 必须大于0，其计算结果由入参决定，公式为： :math:`oW = (iW - 1) \times sW - 2 \times padW + dW \times (kW - 1) + out\_padW + 1`。


    参数：
        - **input** (Tensor) - 输入Tensor，shape为 :math:`(minibatch, in\_channels, iD, iH, iW)` 或 :math:`(in\_channels, iD, iH, iW)` 。
        - **weight** (Tensor) - 卷积核，shape为 :math:`(in\_channels, \frac{out\_channels}{\text{groups}}, kD, kH, kW)` 。
        - **bias** (Tensor, 可选) - 偏置，shape为 :math:`(out\_channels)` 。默认值： ``None`` 。
        - **stride** (Union[int, tuple(int), list[int]], 可选) - 卷积的步长。可以为1个整数或1个元组 :math:`(sD, sH, sW)` 。默认值： ``1`` 。
        - **padding** (Union[int, tuple(int), list[int]], 可选) - :math:`dilation * (kernel\_size - 1) - padding` 零填充将添加到输入中每个维度的两侧。可以为1个整数或1个元组 :math:`(padD, padH, padW)` 。默认值： ``0`` 。
        - **output_padding** (Union[int, tuple(int), list[int]], 可选) - 在输出形状中每个维度的一侧增加额外的尺寸。可以为1个整数或1个元组 :math:`(out\_padD, out\_padH, out\_padW)` 。默认值： ``0`` 。
        - **groups** (int, 可选) - 将输入分成 `groups` 组。:math:`in\_channels` 应能被 `groups` 整除。默认值： ``1`` 。
        - **dilation** (Union[int, tuple(int), list[int]], 可选) - 内核元素之间的间距。可以为1个整数或1个元组 :math:`(dD, dH, dW)` 。默认值： ``1`` 。

    返回：
        Tensor， shape为 :math:`(minibatch, out\_channels, oD, oH, oW)` 或 :math:`(out\_channels, oD, oH, oW)` 。其中：

        .. math::
            oD = (iD - 1) \times sD - 2 \times padD + dD \times (kD - 1) + out\_padD + 1
        .. math::
            oH = (iH - 1) \times sH - 2 \times padH + dH \times (kH - 1) + out\_padH + 1
        .. math::
            oW = (iW - 1) \times sW - 2 \times padW + dW \times (kW - 1) + out\_padW + 1

    异常：
        - **TypeError** - `stride`， `padding`， `output_padding` 或 `dilation` 既不是int也不是tuple或list。
        - **TypeError** - `groups` 不是int。
        - **ValueError** - `bias` 的shape不是 :math:`(out\_channels)` 。
        - **ValueError** - `stride` 或 `dilation` 小于1。
        - **ValueError** - `padding` 或 `output_padding` 小于0。
        - **ValueError** - `stride`， `padding`， `output_padding` 或 `dilation` 是tuple且其长度不等于3。
