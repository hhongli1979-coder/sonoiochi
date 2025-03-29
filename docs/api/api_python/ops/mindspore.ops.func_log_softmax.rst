mindspore.ops.log_softmax
=========================

.. py:function:: mindspore.ops.log_softmax(logits, axis=-1)

    在指定轴上对输入tensor应用LogSoftmax函数。

    假设在指定轴上， :math:`x` 对应每个元素 :math:`x_i` ，则LogSoftmax函数如下所示：

    .. math::
        \text{output}(x_i) = \log \left(\frac{\exp(x_i)} {\sum_{j = 0}^{N-1}\exp(x_j)}\right),

    其中， :math:`N` 为tensor长度。

    参数：
        - **logits** (Tensor) - 输入tensor，上述公式中的 :math:`x` ，shape为 :math:`(N, *)` ，其中 :math:`*` 表示任意数量的附加维度。
        - **axis** (int) - 指定进行运算的轴。默认 ``-1`` 。

    返回：
        Tensor
