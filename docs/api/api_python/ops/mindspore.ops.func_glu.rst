mindspore.ops.glu
=================

.. py:function:: mindspore.ops.glu(x, axis=-1)

    逐元素计算输入的门线性单元（Gated Linear Unit）激活函数值。

    .. math::
        {GLU}(a, b)= a \otimes \sigma(b)

    其中，:math:`a` 表示输入x拆分后tensor的前一半元素，:math:`b` 表示输入拆分tensor的另一半元素。:math:`\sigma` 是sigmoid函数， :math:`\otimes` 是Hadamard乘积。
    请参考 `Language Modeling with Gated Convluational Networks <https://arxiv.org/abs/1612.08083>`_ 。

    参数：
        - **x** (Tensor) - 输入tensor，shape为 :math:`(\ast_1, N, \ast_2)` ，其中 `*` 为任意额外维度。
        - **axis** (int，可选) - 指定分割轴。默认 ``-1`` 。

    返回：
        Tensor，shape为 :math:`(\ast_1, M, \ast_2)`，其中 :math:`M=N/2`。
