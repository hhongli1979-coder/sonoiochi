mindspore.mint.nn.ReLU6
=======================

.. py:class:: mindspore.mint.nn.ReLU6(inplace=False)

    逐元素计算ReLU6（修正线性单元上限为6）激活函数。

    .. math::

        \text{ReLU6}(input) = \min(\max(0, input), 6)

    .. note::
        输出为负的神经元会被抑制，大于6的输出会被截断为6。

    更多详情参考 :func:`mindspore.mint.nn.functional.relu6`。

    ReLU6激活函数图：

    .. image:: ../images/ReLU6.png
        :align: center

    输入：
        - **input** (Tensor) - 输入 tensor，shape 不受限制。

    输出：
        Tensor，数据类型和shape与输入 tensor 相同。

