mindspore.ops.hardswish
=======================

.. py:function:: mindspore.ops.hardswish(input)

    逐元素计算输入的Hard Swish激活函数值。

    Hard Swish定义如下：

    .. math::
        \text{Hardswish}(input) =
        \begin{cases}
        0, & \text{ if } input \leq -3, \\
        input, & \text{ if } input \geq +3, \\
        input*(input + 3)/6, & \text{ otherwise }
        \end{cases}

    HardSwish函数图：

    .. image:: ../images/Hardswish.png
        :align: center

    参数：
        - **input** (Tensor) - 输入tensor。

    返回：
        Tensor
