mindspore.mint.nn.AdaptiveAvgPool1d
====================================

.. py:class:: mindspore.mint.nn.AdaptiveAvgPool1d(output_size)

    对由多个输入平面组成的输入信号，运用一维自适应平均池化。

    对于任何输入大小，输出大小均为 :math:`L_{out}`。
    输出特征的数量等于输入平面的数量。

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **output_size** (int) - 目标输出大小 :math:`L_{out}`。

    输入：
        - **input** (Tensor) - 输入 tensor，shape为 :math:`(N, C, L_{in})` 或 :math:`(C, L_{in})`，其中 `N` 是批处理大小，`C` 是通道数，`L_{in}` 是输入长度。

    输出：
        Tensor，输出，具有与输入 `input` 相同的shape和数据类型。
