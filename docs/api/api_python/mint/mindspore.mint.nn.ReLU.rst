mindspore.mint.nn.ReLU
======================

.. py:class:: mindspore.mint.nn.ReLU

    逐元素计算ReLU（修正线性单元）激活函数。

    .. math::

        \text{ReLU}(input) = (input)^+ = \max(0, input),

    逐元素求 :math:`\max(0, input)`。

    .. note::
        输出为负的神经元会被抑制，正值保持不变。

    ReLU激活函数图：

    .. image:: ../images/ReLU.png
        :align: center

    输入：
        - **input** (Tensor) - 输入 tensor，shape 不受限制。

    输出：
        Tensor，数据类型和shape与输入 tensor 相同。

    异常：
        - **TypeError** - `input` 的数据类型不支持。
