mindspore.mint.nn.functional.conv_transpose3d
=============================================

.. py:class:: mindspore.mint.nn.functional.conv_transpose3d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1)

    将3D转置卷积运算应用于由多个输入平面组成的输入图像，有时也称为反卷积（尽管它不是实际的反卷积）。

    更多参考详见 :func:`mindspore.mint.nn.ConvTranspose3d`。

    .. warning::
        - 这是一个实验性API，后续可能修改或删除。
        - 在输入非连续场景下， `output_padding` 必须小于 `stride` 。

    参数：
        - **input** (Tensor) - 输入Tensor，shape为 :math:`(minibatch, in\_channels, iT, iH, iW)` 或 :math:`(in\_channels, iT, iH, iW)` 。
        - **weight** (Tensor) - 卷积核，shape为 :math:`(in\_channels, \frac{out\_channels}{\text{groups}}, kT, kH, kW)` 。
        - **bias** (Tensor, 可选) - 偏置，shape为 :math:`(out\_channels)` 。默认值： ``None`` 。
        - **stride** (Union[int, tuple(int), list[int]], 可选) - 卷积的步长。可以为1个整数或1个元组 :math:`(sT, sH, sW)` 。默认值： ``1`` 。
        - **padding** (Union[int, tuple(int), list[int]], 可选) - :math:`dilation * (kernel\_size - 1) - padding` 零填充将添加到输入中每个维度的两侧。可以为1个整数或1个元组 :math:`(padT, padH, padW)` 。默认值： ``0`` 。
        - **output_padding** (Union[int, tuple(int), list[int]], 可选) - 在输出形状中每个维度的一侧增加额外的尺寸。可以为1个整数或1个元组 :math:`(out\_padT, out\_padH, out\_padW)` 。默认值： ``0`` 。
        - **groups** (int, 可选) - 将输入分成 `groups` 组。:math:`in\_channels` 应能被 `groups` 整除。默认值： ``1`` 。
        - **dilation** (Union[int, tuple(int), list[int]], 可选) - 内核元素之间的间距。可以为1个整数或1个元组 :math:`(dT, dH, dW)` 。默认值： ``1`` 。

    返回：
        Tensor， shape为 :math:`(minibatch, out\_channels, oT, oH, oW)` 或 :math:`(out\_channels, oT, oH, oW)` 。其中：

        .. math::
            oT = (iT - 1) \times sT - 2 \times padT + dT \times (kT - 1) + out\_padT + 1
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
