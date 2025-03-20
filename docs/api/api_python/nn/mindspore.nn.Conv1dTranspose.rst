mindspore.nn.Conv1dTranspose
=============================

.. py:class:: mindspore.nn.Conv1dTranspose(in_channels, out_channels, kernel_size, stride=1, pad_mode='same', padding=0, dilation=1, group=1, has_bias=False, weight_init=None, bias_init=None, dtype=mstype.float32)

    一维转置卷积层，可以视为 Conv1d 对输入求梯度。

    输入与输出的 shape 通常为 ``NCL``，其中
    - :math:`N` 为 batch size
    - :math:`C` 为通道数
    - :math:`L` 为序列长度

    参数：
        - **in_channels** (int) - 输入 tensor 通道数。
        - **out_channels** (int) - 输出 tensor 通道数。
        - **kernel_size** (int) - 卷积核尺寸。
        - **stride** (int) - 卷积核移动步长，默认值：``1`` 。
        - **pad_mode** (str，可选) - 填充模式，可选值为 ``"same"`` ， ``"valid"`` 或 ``"pad"`` 。``"pad"`` 模式需指定 ``padding`` 值。默认值： ``"same"`` 。
        - **padding** (int) - `pad_mode` 为 ``"pad"`` 时，输入两端填充0的数量。默认值： ``0`` 。
        - **dilation** (int) - 卷积核间距尺寸。默认值： ``1`` 。
        - **group** (int) - 分组卷积组数。 `in_channels` 和 `out_channels` 必须可被 `group` 整除。当 `group` 大于 1 时，暂不支持 Ascend 平台。默认值：``1`` 。
        - **has_bias** (bool) - 是否添加偏置参数。默认值： ``False`` 。
        - **weight_init** (Union[Tensor, str, Initializer, numbers.Number]) - 权重参数的初始化方法。权重参数初始化方法。 str 类型可选 ``"TruncatedNormal"`` ， ``"Normal"`` ， ``"Uniform"`` ， ``"HeUniform"``， ``"XavierUniform"``， ``"One"`` 和 ``"Zero"``，也可接受别名 ``"xavier_uniform"`` ， ``"he_uniform"`` ， ``"ones"`` 和 ``"zeros"`` 。更多细节请参考 `Initializer <https://www.mindspore.cn/docs/zh-CN/master/api_python/mindspore.common.initializer.html>`_。默认值： ``None`` ，使用 ``"HeUniform"`` 初始化。
        - **bias_init** (Union[Tensor, str, Initializer, numbers.Number]) - 偏置参数的初始化方法。可使用的初始化方法与 `weight_init` 相同。默认值： ``None`` ，使用 ``"Uniform"`` 初始化。
        - **dtype** (:class:`mindspore.dtype`) - 参数的数据类型。默认值： ``mstype.float32`` 。

    `pad_mode`与 `padding` 参数共同控制对输入 tensor 填充 0。

    `pad_mode` 可选值使用说明：
    
      - ``"same"``：对输入两端填充，使得 `stride` 为 ``1`` 时，输入和输出的 shape 一致。待填充量由算子内部计算，若为偶数，则均匀填充在两端，若为奇数，多余的填充量将补充在右端。该模式下 `padding` 必须为0。
      - ``"valid"``：不对输入进行填充，返回输出可能的最大长度，如果不能构成一个完整 stride，额外的像素将被丢弃。该模式下 `padding` 必须为0。
      - ``"pad"``：对输入两端填充指定的量。填充的量由 `padding` 参数指定。该模式下 `padding` 必须大于或等于0。


    输入：
        Tensor，shape 为 :math:`(N, C_{in}, L_{in})` 。

    输出：
        Tensor，shape为 :math:`(N, C_{out}, L_{out})` 。

        - `pad_mode` 为 ``"same"`` 时：
          :math:`L_{out} = \frac{ L_{in} + \text{stride} - 1 }{ \text{stride} }`
        - `pad_mode` 为 ``"valid"`` 时：
          :math:`L_{out} = (L_{in} - 1) \times \text{stride} + \text{dilation} \times (\text{kernel_size} - 1) + 1`
        - `pad_mode` 为 ``"pad"`` 时：
          :math:`L_{out} = (L_{in} - 1) \times \text{stride} - 2 \times \text{padding} + \text{dilation} \times (\text{kernel_size} - 1) + 1`

