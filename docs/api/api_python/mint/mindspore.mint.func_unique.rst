mindspore.mint.unique
=====================

.. py:function:: mindspore.mint.unique(input, sorted=True, return_inverse=False, return_counts=False, dim=None)

    对输入tensor中元素去重。

    在 `return_inverse=True` 时，会返回一个索引tensor，包含输入tensor中的元素在输出tensor中的索引；

    在 `return_counts=True` 时，会返回一个tensor，表示输出元素在输入中的个数。

    参数：
        - **input** (Tensor) - 输入tensor。
        - **sorted** (bool，可选) - 输出是否需要进行升序排序。默认 ``True`` 。
        - **return_inverse** (bool，可选) - 是否输出 `input` 在 `output` 上对应的index。默认 ``False`` 。
        - **return_counts** (bool，可选) - 是否输出 `output` 中元素的数量。默认 ``False`` 。
        - **dim** (int，可选) - 指定计算维度，当设置为 ``None`` 的时候，对展开的输入做去重操作, 否则，将给定维度的tensor视为一个元素去做去重操作。默认 ``None`` 。

    返回：
        输出为一个tensor，或者以下一个或几个tensor的集合：（`output`，`inverse_indeices`，`counts`）

        - **output** (Tensor) - 与 `input` 数据类型相同的tensor，包含 `input` 中去重后的元素。
        - **inverse_indeices** (Tensor) - 当 `return_inverse=True` 时返回，表示输入tensor中的元素在输出tensor中的索引。当 `dim=None` 时，shape和 `input` 一样；当 `dim` 有值的时候，shape是input.shape[dim]。
        - **counts** (Tensor) - 当 `return_counts=True` 时返回，表示输出tensor中元素在输入tensor中的数量。当 `dim=None` 时，shape和 `output` 一样；当 `dim` 有值的时候，shape是output.shape[dim]。
