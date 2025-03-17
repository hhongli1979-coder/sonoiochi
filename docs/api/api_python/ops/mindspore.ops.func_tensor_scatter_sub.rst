mindspore.ops.tensor_scatter_sub
==================================

.. py:function:: mindspore.ops.tensor_scatter_sub(input_x, indices, updates)

    根据指定的更新值和输入索引，使用减法运算更新输入tensor，返回一个新的tensor。

    .. note::
        如果 `indices` 中的值超出输入 `input_x` 索引范围：GPU平台上相应的 `updates` 不会更新到 `input_x` 且不会抛出索引错误；CPU平台上直接抛出索引错误；Ascend平台不支持越界检查，若越界可能会造成未知错误。

    .. math::
        output[indices] = input\_x - update

    参数：
        - **input_x** (Tensor) - 输入tensor。 `input_x` 的维度必须不小于 `indices.shape[-1]` 。
        - **indices** (Tensor) - 输入tensor的索引，其rank必须至少为2。
        - **updates** (Tensor) - 指定与 `input_x` 相减操作的tensor，其数据类型与 `input_x` 相同。并且shape应等于 :math:`indices.shape[:-1] + input\_x.shape[indices.shape[-1]:]` 。

    返回：
        Tensor

    异常：
        - **ValueError** - `input_x` 的rank小于 `indices.shape` 的最后一维。
        - **RuntimeError** - `indices` 中的值超出了 `input_x` 的索引范围。
