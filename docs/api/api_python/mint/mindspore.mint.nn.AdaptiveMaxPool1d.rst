mindspore.mint.nn.AdaptiveMaxPool1d
====================================

.. py:class:: mindspore.mint.nn.AdaptiveMaxPool1d(input, output_size, return_indices=False)

    对由多个输入平面组成的输入信号应用1D自适应最大池化。

    对于任何输入大小，输出大小为 :math:`L_{out}` 。
    输出特征的数量等于输入平面的数量。

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **output_size** - 目标输出的size :math:`L_{out}` 。
        - **return_indices** (bool，可选) - 如果为 ``True`` ，输出最大值的索引，默认值为 ``False`` 。

    输入：
        - **input** (Tensor) - 输入特征的shape为 :math:`(N, C, L_{in})` 或  :math:`(C, L_{in})` 。
