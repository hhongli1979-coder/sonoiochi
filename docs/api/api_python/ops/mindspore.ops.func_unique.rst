mindspore.ops.unique
====================

.. py:function:: mindspore.ops.unique(input)

    对输入tensor中元素去重，并返回一个索引tensor，包含输入tensor中的元素在输出tensor中的索引。

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **input** (Tensor) - 需要被去重的tensor。

    返回：
        两个tensor组成的tuple(unique_tensor, indices)