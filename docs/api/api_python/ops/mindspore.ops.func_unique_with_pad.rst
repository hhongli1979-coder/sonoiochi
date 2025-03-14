mindspore.ops.unique_with_pad
=============================

.. py:function:: mindspore.ops.unique_with_pad(x, pad_num)

    对输入的一维tensor中元素去重，返回填充后的tensor和相对索引。

    .. warning::
        :func:`mindspore.ops.unique_with_pad` 从2.4版本开始已被弃用，并将在未来版本中被移除。
        请组合使用 :func:`mindspore.ops.unique` 和 :func:`mindspore.ops.pad` 实现同样的功能。

    参数：
        - **x** (Tensor) - 需要被去重的tensor。必须是类型为int32或int64的一维向量。
        - **pad_num** (int) - 填充值。数据类型为int32或int64。

    返回：
        两个tensor组成的tuple(unique_tensor, indices)

        - `unique_tensor` 包含 `x` 中去重后的元素，并用 `pad_num` 填充。
        - `indices` 为索引tensor，包含 `x` 中的元素在unique_tensor中的索引。
