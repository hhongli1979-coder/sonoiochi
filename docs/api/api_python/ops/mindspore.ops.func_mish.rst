mindspore.ops.mish
==================

.. py:function:: mindspore.ops.mish(x)

    逐元素计算输入的MISH（A Self Regularized Non-Monotonic Neural Activation Function 自正则化非单调神经激活函数）值。

    公式如下：

    .. math::
        \text{output} = x * \tanh(\log(1 + \exp(\text{x})))

    更多详细信息请参见 `A Self Regularized Non-Monotonic Neural Activation Function <https://arxiv.org/abs/1908.08681>`_ 。

    Mish激活函数图：

    .. image:: ../images/Mish.png
        :align: center

    参数：
        - **x** (Tensor) - 输入tensor。

    返回：
        Tensor
