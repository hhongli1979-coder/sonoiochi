mindspore.mint.nn.AvgPool3d
============================

.. py:class:: mindspore.mint.nn.AvgPool3d(kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)

    对输入 tensor 应用三维平均池化，可视为三维输入平面的组合。

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **kernel_size** (Union[int, tuple[int], list[int]]) - 指定池化核尺寸大小，可以是单个整数或一个元组 :math:`(kD, kH, kW)`。
        - **stride** (Union[int, tuple[int], list[int]], 可选) - 池化操作的移动步长，可以是单个整数或一个元组 :math:`(sD, sH, sW)`。默认值： ``None``，此时其值等于 `kernel_size`。
        - **padding** (Union[int, tuple[int], list[int]], 可选) - 池化填充长度，可以是单个整数或一个元组 :math:`(padD, padH, padW)`。默认值： ``0``。
        - **ceil_mode** (bool, 可选) - 如果为 ``True``，用ceil代替floor来计算输出的shape。默认值： ``False``。
        - **count_include_pad** (bool, 可选) - 如果为 ``True``，平均计算将包括零填充。默认值： ``True``。
        - **divisor_override** (int, 可选) - 如果指定了该值，它将在平均计算中用作除数，否则，将使用池化区域的大小。默认值： ``None``。

    输入：
        - **input** (Tensor) - 输入 tensor，shape为 :math:`(N, C, D_{in}, H_{in}, W_{in})` 或 :math:`(C, D_{in}, H_{in}, W_{in})`，其中 `N` 是批处理大小，`C` 是通道数，`D_{in}` 是特征深度，`H_{in}` 是特征高度，`W_{in}` 是特征宽度。

    输出：
        Tensor，输出，其shape为 :math:`(N, C, D_{out}, H_{out}, W_{out})` 或 :math:`(C, D_{out}, H_{out}, W_{out})`。

    更多参考详见 :func:`mindspore.mint.nn.functional.avg_pool3d`。
