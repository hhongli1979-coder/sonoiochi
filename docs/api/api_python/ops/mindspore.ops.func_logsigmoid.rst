mindspore.ops.logsigmoid
=============================

.. py:function:: mindspore.ops.logsigmoid(x)

    按元素计算输入的LogSigmoid激活函数值。

    LogSigmoid定义为：

    .. math::
        \text{logsigmoid}(x_{i}) = \log(\frac{1}{1 + \exp(-x_i)}),

    其中，:math:`x_{i}` 是输入tensor的一个元素。

    LogSigmoid函数图：

    .. image:: ../images/LogSigmoid.png
        :align: center

    参数：
        - **x** (Tensor) - 输入tensor。shape为 :math:`(N,*)` ，其中 :math:`*` 表示任意的附加维度。

    返回：
        Tensor
