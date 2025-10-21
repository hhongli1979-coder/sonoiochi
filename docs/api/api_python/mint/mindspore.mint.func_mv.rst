mindspore.mint.mv
==================

.. py:function:: mindspore.mint.mv(input, vec)

    实现矩阵 `input` 和向量 `vec` 相乘。
    如果 `input` 是shape为 :math:`(N,M)` 的tensor， `vec` 是shape为 :math:`(M,)` 的tensor，
    则输出shape为 :math:`(N,)` 的一维tensor。

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **input** (Tensor) - 输入矩阵。
        - **vec** (Tensor) - 输入向量。

    返回：
        Tensor

