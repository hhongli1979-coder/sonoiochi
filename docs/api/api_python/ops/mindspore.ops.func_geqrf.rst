mindspore.ops.geqrf
===================

.. py:function:: mindspore.ops.geqrf(input)

    将矩阵分解为正交矩阵 `Q` 和上三角矩阵 `R` 的乘积。该过程称为QR分解： :math:`A = QR` 。

    `Q` 和 `R` 矩阵都存储在同一个输出Tensor `y` 中。其中，`R` 的元素存储在对角线及上方，而隐式定义矩阵 `Q` 的基本反射器（或户主向量）则存储在对角线下方。

    此函数返回两个Tensor：(`y`, `tau`)。

    .. warning::
        这是一个实验性API，后续可能会被修改或删除。

    参数：
        - **input** (Tensor) - shape为 :math:`(*, m, n)` 的输入矩阵，维度必须大于或等于2，支持的dtype类型包括float32、float64、complex64、complex128。

    返回：
        - **y** (Tensor) - shape为 :math:`(*, m, n)` 的Tensor，与 `input` 具有相同的dtype。
        - **tau** (Tensor) - shape为 :math:`(*, p)` 的Tensor，其中 :math:`p = min(m, n)` ，与 `input` 具有相同的dtype。

    异常：
        - **TypeError** - 如果 `input` 不是Tensor。
        - **TypeError** - 如果 `input` 的dtype不是float32、float64、complex64、complex128中的一个。
        - **ValueError** - 如果 `input` 的维度小于2。
