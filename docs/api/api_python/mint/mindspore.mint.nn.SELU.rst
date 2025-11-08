mindspore.mint.nn.SELU
========================

.. py:class:: mindspore.mint.nn.SELU

    逐元素计算SELU（缩放指数线性单元）激活函数。

    .. math::

        \text{SELU}(input_i) =
        \begin{cases}
            \lambda input_i, & input_i > 0 \\
            \lambda \alpha (e^{input_i} - 1), & 其他
        \end{cases}

    .. note::
        当输入接近零均值和单位方差时，可保持输出的自归一化特性。

    更多参考详见 :func:`mindspore.mint.nn.functional.selu`。

    SELU函数图：

    .. image:: ../images/SeLU.png
        :align: center

    输入：
        - **input** (Tensor) - 输入 tensor，shape 不受限制。

    输出：
        Tensor，数据类型和shape与输入 tensor 相同。

