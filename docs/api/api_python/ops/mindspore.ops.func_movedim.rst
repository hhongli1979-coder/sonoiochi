mindspore.ops.movedim
======================

.. py:function:: mindspore.ops.movedim(x, source, destination)

    调换 `x` 中 `source` 和 `destination` 两个维度的位置。

    参数：
        - **x** (Tensor) - 维度需要被移动的的tensor。
        - **source** (Union[int, sequence[int]]) - 要移动的维度的原始位置。
        - **destination** (Union[int, sequence[int]]) - 每个维度的目标位置。

    返回：
        Tensor
