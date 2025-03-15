mindspore.ops.transpose
=======================

.. py:function:: mindspore.ops.transpose(input, input_perm)

    根据指定的排列对输入的tensor进行数据重排。

    .. note::
        GPU和CPU平台上，如果 `input_perm` 的元素值为负数，则其实际值为 `input_perm[i] + rank(input)` 。 Ascend平台不支持 `input_perm` 元素值为负。

    参数：
        - **input** (Tensor) - 输入tensor
        - **input_perm** (tuple[int]) - 指定的排列顺序。 `input_perm` 的长度应和 `input` 的shape的长度相同，且范围在[-rank(input), rank(input))内。

    返回：
        Tensor