mindspore.ops.hardsigmoid
=========================

.. py:function:: mindspore.ops.hardsigmoid(input)

    逐元素计算输入的Hard Sigmoid激活函数值。

    Hard Sigmoid定义为：

    .. math::
        \text{HardSigmoid}(input) =
        \begin{cases}
        0, & \text{ if } input \leq -3, \\
        1, & \text{ if } input \geq +3, \\
        input/6 + 1/2, & \text{ otherwise }
        \end{cases}

    HardSigmoid函数图：

    .. image:: ../images/Hardsigmoid.png
        :align: center

    参数：
        - **input** (Tensor) - 输入tensor。

    返回：
        Tensor
