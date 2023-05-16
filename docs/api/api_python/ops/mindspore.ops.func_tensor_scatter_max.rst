mindspore.ops.tensor_scatter_max
===================================

.. py:function:: mindspore.ops.tensor_scatter_max(input_x, indices, updates)

    根据指定的更新值 `updates` 和输入索引 `indices` ，通过最大值运算，输出结果以Tensor形式返回。

    索引的最后一个轴是每个索引向量的深度。对于每个索引向量， `updates` 中必须有相应的值。 `updates` 的shape应该等于 `input_x[indices]` 的shape。

    .. note::
        - GPU平台上，如果 `indices` 的某些值超出范围，则相应的 `updates` 不会更新到 `input_x` ，而不是抛出索引错误。CPU平台上直接抛出索引错误。Ascend平台不支持越界检查，若越界可能会造成未知错误。

    参数：
        - **input_x** (Tensor) - 输入Tensor。 `input_x` 的维度必须不小于indices.shape[-1]。
        - **indices** (Tensor) - 输入Tensor的索引，数据类型为int32或int64。其rank必须至少为2。
        - **updates** (Tensor) - 指定与 `input_x` 取最大值操作的Tensor，其数据类型与 `input_x` 相同。并且其shape应该等于indices.shape[:-1] + input_x.shape[indices.shape[-1]:]。

    返回：
        Tensor，shape和数据类型与输入 `input_x` 相同。

    异常：
        - **TypeError** - `indices` 的数据类型不为int32或int64。
        - **ValueError** - `input_x` 的shape长度小于 `indices` 的shape的最后一个维度。
        - **RuntimeError** - 在CPU后端中，`indices` 中的值超出了 `input_x` 的索引范围。
