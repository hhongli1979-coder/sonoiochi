mindspore.mint.log2
===================

.. py:function:: mindspore.mint.log2(input)

    逐元素计算输入tensor以2为底的对数。

    .. math::
        y_i = \log_2(input_i)

    .. warning::
        - 如果输入值在(0, 0.01]或[0.95, 1.05]范围内，则输出精度可能会存在误差。

    参数：
        - **input** (Tensor) - 输入tensor。

    返回：
        Tensor