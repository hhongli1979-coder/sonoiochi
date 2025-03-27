mindspore.ops.tensor_scatter_mul
================================

.. py:function:: mindspore.ops.tensor_scatter_mul(input_x, indices, updates)

    根据指定的更新值和输入索引，使用乘法运算更新输入tensor，返回一个新的tensor。

    .. note::
        如果 `indices` 中的值超出输入 `input_x` 索引范围：

        - GPU平台上相应的 `updates` 不会更新到 `input_x` 且不会抛出索引错误。
        - CPU平台上直接抛出索引错误。
        - Ascend平台不支持越界检查，若越界可能会造成未知错误。

    .. math::
        output\left [indices  \right ] = input\_x\times  update

    参数：
        - **input_x** (Tensor) - 输入tensor。 `input_x` 的维度必须不小于 `indices.shape[-1]` 。
        - **indices** (Tensor) - `input_x` 执行scatter操作的目标索引，其秩必须大于等于2。
        - **updates** (Tensor) - 指定与 `input_x` 相乘操作的tensor，其数据类型与 `input_x` 相同。并且shape应等于 :math:`indices.shape[:-1] + input\_x.shape[indices.shape[-1]:]`。

    返回：
        Tensor
