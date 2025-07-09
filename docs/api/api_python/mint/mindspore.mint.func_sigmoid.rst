mindspore.mint.sigmoid
======================

.. py:function:: mindspore.mint.sigmoid(input)

    逐元素计算Sigmoid激活函数。Sigmoid函数定义为：

    .. math::

        \text{sigmoid}(x_i) = \frac{1}{1 + \exp(-x_i)}

    其中 :math:`x_i` 是x的一个元素。

    Sigmoid函数图：

    .. image:: ../images/Sigmoid.png
        :align: center

    参数：
        - **input** (Tensor) - 输入tensor。

    返回：
        Tensor
