mindspore.nn.Conv2dTranspose
============================

.. py:class:: mindspore.nn.Conv2dTranspose(in_channels, out_channels, kernel_size, stride=1, pad_mode="same", padding=0, output_padding=0, dilation=1, group=1, has_bias=False, weight_init=None, bias_init=None, dtype=mstype.float32)

    二维转置卷积层，可以视为 Conv2d 对输入求梯度。

    输入与输出的 shape 通常为 ``NCHW`` ，其中
    - :math:`N` 为 batch size
    - :math:`C` 为通道数
    - :math:`H` 为特征高度
    - :math:`W` 为特征宽度

    参数：
        - **in_channels** (int) - 输入 tensor 的通道数。
        - **out_channels** (int) - 输出 tensor 的通道数。
        - **kernel_size** (Union[int, tuple[int]]) - 卷积核尺寸。
        - **stride** (Union[int, tuple[int]]) - 卷积核移动步长。默认值： ``1`` 。
        - **pad_mode** (str，可选) - 填充模式，填充值为0。可选值为 ``"same"`` ， ``"valid"`` 或 ``"pad"`` 。默认值： ``"same"`` 。
        - **padding** (Union[int, tuple[int]]，可选) - 输入的各维度填充数量。默认值： ``0`` 。
        - **output_padding** (Union[int, tuple[int]]) - 输出的各维度填充的数量。默认值： ``0`` 。
        - **dilation** (Union[int, tuple[int]]) - 卷积核间距尺寸。默认值： ``1`` 。
        - **group** (int) - 分组卷积组数。默认值： ``1`` 。
        - **has_bias** (bool) - 是否添加偏置参数。默认值： ``False`` 。
        - **weight_init** (Union[Tensor, str, Initializer, numbers.Number]) - 权重参数的初始化方法。权重参数初始化方法。 str 类型可选 ``"TruncatedNormal"`` ， ``"Normal"`` ， ``"Uniform"`` ， ``"HeUniform"``， ``"XavierUniform"``， ``"One"`` 和 ``"Zero"``，也可接受别名 ``"xavier_uniform"`` ， ``"he_uniform"`` ， ``"ones"`` 和 ``"zeros"`` 。更多细节请参考 `Initializer <https://www.mindspore.cn/docs/zh-CN/master/api_python/mindspore.common.initializer.html>`_。默认值： ``None`` ，使用 ``"HeUniform"`` 初始化。
        - **bias_init** (Union[Tensor, str, Initializer, numbers.Number]) - 偏置参数的初始化方法。可使用的初始化方法与 `weight_init` 相同。默认值： ``None`` ，使用 ``"Uniform"`` 初始化。
        - **dtype** (:class:`mindspore.dtype`) - 参数数据类型。默认值： ``mstype.float32`` 。

    `pad_mode`与 `padding` 参数共同控制对输入 tensor 填充 0。

    `pad_mode` 可选值使用说明：

        - ``"same"``：对输入的高度和宽度填充，使得 `stride` 为 ``1`` 时，输入和输出的 shape 一致。待填充量由算子内部计算，若为偶数，则均匀填充在四周，若为奇数，多余的填充量将补充在底部/右侧。该模式下 `padding` 必须为0。
        - ``"valid"``：不对输入进行填充，返回输出可能的最大高度和宽度，如果不能构成一个完整 stride，额外的像素将被丢弃。该模式下 `padding` 必须为0。
        - ``"pad"``：对输入的高度和宽度填充指定的量。填充的量由 `padding` 参数指定。该模式下 `padding` 必须大于或等于0。


    输入：
        Tensor，shape 为 :math:`(N, C_{in}, H_{in}, W_{in})`。

    输出：
        Tensor，shape为 :math:`(N, C_{out}, H_{out}, W_{out})` 。

        - `pad_mode` 为 ``"same"`` 时：

        .. math::
            \begin{array}{ll} \\
                H_{out} = \text H_{in}\times \text {stride[0]} \\
                W_{out} = \text W_{in}\times \text {stride[1]} \\
            \end{array}

        - `pad_mode` 为 ``"valid"`` 时：

        .. math::
            \begin{array}{ll} \\
                H_{out} = \text H_{in}\times \text {stride[0]} + \max\{(\text{dilation[0]} - 1) \times
                (\text{kernel_size[0]} - 1) - \text {stride[0]}, 0 \} \\
                W_{out} = \text W_{in}\times \text {stride[1]} + \max\{(\text{dilation[1]} - 1) \times
                (\text{kernel_size[1]} - 1) - \text {stride[1]}, 0 \} \\
            \end{array}

        - `pad_mode` 为 ``"pad"`` 时：

        .. math::
            \begin{array}{ll} \\
                H_{out} = \text H_{in}\times \text {stride[0]} - (padding[0] + padding[1])
                + \text{kernel_size[0]} + (\text{dilation[0]} - 1) \times
                (\text{kernel_size[0]} - 1) - \text {stride[0]} + \text {output_padding[0]} \\
                W_{out} = \text W_{in}\times \text {stride[1]} - (padding[2] + padding[3])
                + \text{kernel_size[1]} + (\text{dilation[1]} - 1) \times
                (\text{kernel_size[1]} - 1) - \text {stride[1]} + \text {output_padding[1]} \\
            \end{array}
