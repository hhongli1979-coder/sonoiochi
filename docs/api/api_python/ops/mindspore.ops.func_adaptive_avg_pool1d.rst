mindspore.ops.adaptive_avg_pool1d
=================================

.. py:function:: mindspore.ops.adaptive_avg_pool1d(input, output_size)

    一维自适应平均池化。

    输入tensor的shape为 :math:`(N, C, L_{in})` 。
    输出的shape为 :math:`(N, C, L_{out})`，其中 :math:`L_{out}` 由 `output_size` 指定。

    .. note::
        :math:`L_{in}` 必须能被 `output_size` 整除。

    参数：
        - **input** (Tensor) - 三维输入tensor。
        - **output_size** (int) - 返回tensor的最后一维大小 :math:`L_{out}` 。

    返回：
        Tensor

    异常：
        - **ValueError** - 如果 `input` 的最后一维尺寸小于 `output_size` 。