mindspore.mint.nn.Sigmoid
=============================

.. py:class:: mindspore.mint.nn.Sigmoid

    逐元素计算Sigmoid激活函数。

    Sigmoid函数定义为：

    .. math::

        \text{sigmoid}(x_i) = \frac{1}{1 + \exp(-x_i)},

    其中 :math:`x_i` 是x的一个元素。

    Sigmoid函数图：

    .. image:: ../images/Sigmoid.png
        :align: center

    输入：
        - **input** (Tensor) - 输入tensor，即为上述公式中的 :math:`x`。数据类型为mindspore.float16、mindspore.float32、mindspore.float64、mindspore.complex64或mindspore.complex128。任意维度的tensor。

    输出：
        Tensor，数据类型和shape与 `input` 的相同。