mindspore.ops.hardshrink
========================

.. py:function:: mindspore.ops.hardshrink(input, lambd=0.5)

    逐元素计算输入的Hard Shrink激活函数值。

    公式定义如下：

    .. math::
        \text{HardShrink}(x) =
        \begin{cases}
        x, & \text{ if } x > \lambda \\
        x, & \text{ if } x < -\lambda \\
        0, & \text{ otherwise }
        \end{cases}

    HardShrink激活函数图：

    .. image:: ../images/Hardshrink.png
        :align: center

    参数：
        - **input** (Tensor) - 输入tensor。
        - **lambd** (number，可选) - Hard Shrink公式定义的阈值 :math:`\lambda` 。默认 ``0.5`` 。

    返回：
        Tensor
