mindspore.nn.Conv3d
=============================

.. py:class:: mindspore.nn.Conv3d(in_channels, out_channels, kernel_size, stride=1, pad_mode='same', padding=0, dilation=1, group=1, has_bias=False, weight_init=None, bias_init=None, data_format='NCDHW', dtype=mstype.float32)

    三维卷积层。

    通常情况下，shape 为 :math:`(N, C_{in}, D_{in}, H_{in}, W_{in})` 的输入根据以下公式计算得到 shape 为 :math:`(N, C_{out}, D_{out}, H_{out}, W_{out})` 的输出：
    
    .. math::

        \text{out}(N_i, C_{\text{out}_j}) = \text{bias}(C_{\text{out}_j}) +
        \sum_{k = 0}^{C_{in} - 1} \text{ccor}({\text{weight}(C_{\text{out}_j}, k), \text{input}(N_i, k)})

    其中，
    - :math:`N` 为 batch size
    - :math:`C` 为通道数
    - :math:`D` 为特征深度
    - :math:`H` 为特征高度
    - :math:`W` 为特征宽度
    - :math:`bias` 为输出偏置
    - :math:`ccor` 为 `cross-correlation <https://en.wikipedia.org/wiki/Cross-correlation>`_ 操作

    想更深入了解卷积层，请参考论文 `Gradient Based Learning Applied to Document Recognition <http://vision.stanford.edu/cs598_spring07/papers/Lecun98.pdf>`_ 。

    参数：
        - **in_channels** (int) - 输入 tensor 的通道数。
        - **out_channels** (int) - 输出 tensor 的通道数。
        - **kernel_size** (Union[int, tuple[int]]) - 卷积核尺寸。
        - **stride** (Union[int, tuple[int]]，可选) - 卷积核移动步长。默认值： ``1`` 。
        - **pad_mode** (str，可选) - 填充模式。可选值为 ``"same"`` ， ``"valid"`` 或 ``"pad"`` 。 ``"pad"`` 模式需指定 ``padding`` 值。默认值： ``"same"`` 。
        - **padding** (Union(int, tuple[int])，可选) - `pad_mode` 为 ``"pad"`` 时，输入的深度、高度和宽度方向上填充的数量。默认值： ``0`` 。
        - **dilation** (Union[int, tuple[int]]，可选) - 卷积核间距尺寸。默认值： ``1`` 。
        - **group** (int，可选) - 分组卷积组数。默认值： ``1`` 。
        - **has_bias** (bool，可选) - 是否添加偏置参数。默认值： ``False`` 。
        - **weight_init** (Union[Tensor, str, Initializer, numbers.Number]，可选) - 权重参数初始化方法。str 类型可选 ``"TruncatedNormal"`` ， ``"Normal"`` ， ``"Uniform"`` ， ``"HeUniform"``， ``"XavierUniform"``， ``"One"`` 和 ``"Zero"``，也可接受别名 ``"xavier_uniform"`` ， ``"he_uniform"`` ， ``"ones"`` 和 ``"zeros"`` 。更多细节请参考 `Initializer <https://www.mindspore.cn/docs/zh-CN/master/api_python/mindspore.common.initializer.html>`_。默认值： ``None`` ，使用 ``"HeUniform"`` 初始化。
        - **bias_init** (Union[Tensor, str, Initializer, numbers.Number]，可选) - 偏置参数初始化方法。可选值与 `weight_init` 相同。默认值： ``None`` ，使用 ``"Uniform"`` 初始化。
        - **data_format** (str，可选) - 数据格式，仅支持 ``'NCDHW'`` 。
        - **dtype** (:class:`mindspore.dtype`) - 参数数据类型。默认值： ``mstype.float32`` 。

    `pad_mode`与 `padding` 参数共同控制对输入 tensor 填充 0。

    `pad_mode` 可选值使用说明：
        - ``"same"``：对输入的深度、高度和宽度填充，使得 `stride` 为 ``1`` 时，输入和输出的 shape 一致。待填充的量由算子内部计算，若为偶数，则均匀地填充在四周，若为奇数，多余的填充量将补充在前方/底部/右侧。该模式下 `padding` 必须为0。
        - ``"valid"``：不对输入进行填充，返回输出可能的最大深度、高度和宽度，如果不能构成一个完整 stride，额外的像素将被丢弃。该模式下 `padding` 必须为0。
        - ``"pad"``：对输入的深度、高度和宽度填充指定的量。填充量由 `padding` 参数指定。该模式下 `padding` 必须大于或等于0。

    输入：
        Tensor，shape为 :math:`(N, C_{in}, D_{in}, H_{in}, W_{in})`。

    输出：
        Tensor，shape为 :math:`(N, C_{out}, D_{out}, H_{out}, W_{out})`。

        - `pad_mode` 为 ``"same"`` 时：

        .. math::
            \begin{array}{ll} \\
                D_{out} = \left \lceil{\frac{D_{in}}{\text{stride[0]}}} \right \rceil \\
                H_{out} = \left \lceil{\frac{H_{in}}{\text{stride[1]}}} \right \rceil \\
                W_{out} = \left \lceil{\frac{W_{in}}{\text{stride[2]}}} \right \rceil \\
            \end{array}

        - `pad_mode` 为 ``"valid"`` 时：

        .. math::
            \begin{array}{ll} \\
                D_{out} = \left \lfloor{\frac{D_{in} - \text{dilation[0]} \times (\text{kernel_size[0]} - 1) }
                {\text{stride[0]}} + 1} \right \rfloor \\
                H_{out} = \left \lfloor{\frac{H_{in} - \text{dilation[1]} \times (\text{kernel_size[1]} - 1) }
                {\text{stride[1]}} + 1} \right \rfloor \\
                W_{out} = \left \lfloor{\frac{W_{in} - \text{dilation[2]} \times (\text{kernel_size[2]} - 1) }
                {\text{stride[2]}} + 1} \right \rfloor \\
            \end{array}

        - `pad_mode` 为 ``"pad"`` 时：

        .. math::
            \begin{array}{ll} \\
                D_{out} = \left \lfloor{\frac{D_{in} + padding[0] + padding[1] - (\text{dilation[0]} - 1) \times
                \text{kernel_size[0]} - 1 }{\text{stride[0]}} + 1} \right \rfloor \\
                H_{out} = \left \lfloor{\frac{H_{in} + padding[2] + padding[3] - (\text{dilation[1]} - 1) \times
                \text{kernel_size[1]} - 1 }{\text{stride[1]}} + 1} \right \rfloor \\
                W_{out} = \left \lfloor{\frac{W_{in} + padding[4] + padding[5] - (\text{dilation[2]} - 1) \times
                \text{kernel_size[2]} - 1 }{\text{stride[2]}} + 1} \right \rfloor \\
            \end{array}


    .. note::
        Ascend 平台的输入数据类型目前只支持 float16。CPU 和 GPU 平台的输入数据类型支持 float16 和 float32。

    .. note::
        Ascend 平台目前只支持深度卷积场景下的分组卷积运算： `group>1` 时必须满足 `in\_channels` = `out\_channels` = `group` 的约束条件。
