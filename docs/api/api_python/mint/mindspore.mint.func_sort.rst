mindspore.mint.sort
====================

.. py:function:: mindspore.mint.sort(input, *, dim=-1, descending=False, stable=False)

    按指定顺序对输入tensor的指定维度上的元素进行排序。

    .. warning::
        目前能良好支持的数据类型有：mindspore.float16、mindspore.uint8、mindspore.int8、mindspore.int16、mindspore.int32、mindspore.int64。如果使用mindspore.float32，可能产生精度误差。

    参数：
        - **input** (Tensor) - 输入tensor，shape为 :math:`(N,*)` ，其中 :math:`*` 表示任意数量的的额外维度。

    关键字参数：
        - **dim** (int，可选) - 指定排序的维度。默认 ``-1`` ，表示指定最后一维。
        - **descending** (bool，可选) - 按降序还是升序排序。如果为 ``True`` ，则元素按降序排列，否则按升序排列。默认 ``False`` 。
        - **stable** (bool，可选) - 是否使用稳定排序算法。 默认 ``False`` 。

    返回：
        - **values** (Tensor) - 排序后的值，其shape和数据类型与输入一致。
        - **indices** (Tensor) - 返回值在原输入tensor里对应的索引，数据类型为mindspore.int64。

    异常：
        - **ValueError** - `dim` 不在[-len(input.shape), len(input.shape))范围内。
