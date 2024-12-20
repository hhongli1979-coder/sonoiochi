mindspore.mint.aminmax
======================

.. py:function:: mindspore.mint.aminmax(input, *, dim=None, keepdim=False)

    返回输入Tensor在指定轴上的最小值和最大值。

    .. warning::
        这是一个实验性API，后续可能修改或删除。
    
    参数：
        - **input** (Tensor) - 输入Tensor，可以是任意维度。设输入Tensor的shape为 :math:`(x_1, x_2, ..., x_N)` 。

    关键字参数：
        - **dim** (int，可选) - 要进行规约计算的维度。 `dim` 必须在 :math:`[-rank, rank)` 范围内，其中 “rank” 是 `input` 的维度。
          如果 `dim` 是 ``None`` ，则计算整个输入Tensor的最大值和最小值。默认值： ``None`` 。
        - **keepdim** (bool，可选) - 是否保留维度。如果为 ``True`` ，则输出shape与输入shape一致，否则移除规约计算的维度 `dim` 。默认值： ``False`` 。

    返回：
        tuple (Tensor)，包含输入Tensor在指定轴上的最小值和最大值。

        - `keepdim` 为 ``True`` ，输出shape为： :math:`(x_1, x_2, ..., x_{dim-1}, 1, x_{dim+1}, ..., x_N)` 。
        - `keepdim` 为 ``False`` ，输出shape为： :math:`(x_1, x_2, ..., x_{dim-1}, x_{dim+1}, ..., x_N)` 。

    异常：
        - **TypeError** - `keepdim` 不是bool类型。
        - **TypeError** - `dim` 不是int类型也不是None。
        - **ValueError** - `dim` 不在 :math:`[-rank, rank)` 范围内。
