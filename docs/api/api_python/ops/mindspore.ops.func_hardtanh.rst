mindspore.ops.hardtanh
======================

.. py:function:: mindspore.ops.hardtanh(input, min_val=-1.0, max_val=1.0)

    逐元素计算输入的hardtanh激活函数值。

    函数定义为：

    .. math::
        \text{hardtanh}(input) = \begin{cases}
            max\_val, & \text{ if } input > max\_val \\
            min\_val, & \text{ if } input < min\_val \\
            input, & \text{ otherwise. }
        \end{cases}

    线性区域范围 :math:`[min\_val, max\_val]` 可以使用 `min_val` 和 `max_val` 进行调整。

    Hardtanh函数图：

    .. image:: ../images/Hardtanh.png
        :align: center

    参数：
        - **input** (Tensor) - 输入tensor。
        - **min_val** (Union[int, float]，可选) - 线性区域范围的最小值。默认 ``-1.0`` 。
        - **max_val** (Union[int, float]，可选) - 线性区域范围的最大值。默认 ``1.0`` 。

    返回：
        Tensor
