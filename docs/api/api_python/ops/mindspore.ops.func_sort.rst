mindspore.ops.sort
==================

.. py:function:: mindspore.ops.sort(input_x, axis=-1, descending=False)

    对输入tensor指定轴的元素进行排序。

    参数：
        - **input_x** (Tensor) - 进行排序的tensor。
        - **axis** (int，可选) - 指定排序的轴。默认 ``-1`` ，表示指定最后一维。当前Ascend后端只支持对最后一维进行排序。
        - **descending** (bool，可选) - 排序方式。 ``True`` 表示按降序排列，否则按升序排列。默认 ``False`` 。

    .. warning::
        目前能良好支持的数据类型有：float16、uint8、int8、int16、int32、int64。如果使用float32，可能产生精度误差。

    返回：
        - **y1** (Tensor) - 排序后的值。
        - **y2** (Tensor) - 排序后的元素在原输入tensor里对应的索引。