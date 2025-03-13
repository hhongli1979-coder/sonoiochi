mindspore.mint.nn.functional.adaptive_max_pool2d
=================================================

.. py:function:: mindspore.mint.nn.functional.adaptive_max_pool2d(input, output_size, return_indices=False)

    二维自适应最大池化。

    输入tensor的shape为 :math:`(N, C, H_{in}, W_{in})` 或 :math:`(C, H_{in}, W_{in})` 。
    输出的shape为 :math:`(N, C, H_{out}, W_{out})` 或 :math:`(C, H_{out}, W_{out})` ，其中 :math:`H_{out}` 和 :math:`W_{out}`由 `output_size` 指定。

    .. math::

        \begin{align}
        h_{start} &= floor(i * H_{in} / H_{out})\\
        h_{end} &= ceil((i + 1) * H_{in} / H_{out})\\
        w_{start} &= floor(j * W_{in} / W_{out})\\
        w_{end} &= ceil((j + 1) * W_{in} / W_{out})\\
        Output(i,j) &= {\max Input[h_{start}:h_{end}, w_{start}:w_{end}]}
        \end{align}

    .. note::
        KBK模式下， `output_size` 不支持mutable类型。

    参数：
        - **input** (Tensor) - 三维或四维输入tensor。
        - **output_size** (Union[int, tuple]) - 返回tensor的最后两维大小 :math:`H_{out}` 和 :math:`W_{out}` 。当为二元tuple时，表示 :math:`(H, W)` 。当为int时，表示 :math:`(H, H)` 。 数据类型可以是int或 ``None`` ，如果为 ``None``，表示与输入的size相同。
        - **return_indices** (bool，可选) - 是否返回最大值的索引，默认 ``False`` 。

    返回：
        Tensor