mindspore.mint.log10
====================

.. py:function:: mindspore.mint.log10(input)

    逐元素计算tensor以10为底的对数。

    .. math::
        y_i = \log_{10}(input_i)

    .. warning::
        - 这是一个实验性API，后续可能修改或删除。
        - 如果输入值在(0, 0.01]或[0.95, 1.05]范围内，则输出精度可能会存在误差。

    参数：
        - **input** (Tensor) - 输入tensor。

    返回：
        Tensor