mindspore.ops.fast_gelu
=========================

.. py:function:: mindspore.ops.fast_gelu(x)

    逐元素计算输入的快速高斯误差线性单元（Fast Gaussian Error Linear Unit）激活函数值。

    FastGeLU定义如下：

    .. math::
        \text{output} = \frac {x} {1 + \exp(-1.702 * \left| x \right|)} * \exp(0.851 * (x - \left| x \right|)),

    FastGelu函数图：

    .. image:: ../images/FastGelu.png
        :align: center

    参数：
        - **x** (Tensor) - 输入tensor。

    返回：
        Tensor
