mindspore.ops.scatter_elements
==============================

.. py:function:: mindspore.ops.scatter_elements(data, indices, updates, axis)

    拷贝输入数据到输出，根据指定的更新值和索引更新输出数据的值。

    对于三维Tensor，输出为：

    .. code-block::

        output[indices[i][j][k]][j][k] = updates[i][j][k]  # if axis == 0

        output[i][indices[i][j][k]][k] = updates[i][j][k]  # if axis == 1

        output[i][j][indices[i][j][k]] = updates[i][j][k]  # if axis == 2

    **参数：**

    - **data** (Tensor) - scatter_elements的输入，维度大于等于1的Tensor 。
    - **indices** (Tensor) - 指定赋值操作的索引，数据类型必须为mindspore.int32或mindspore.int64。每个索引元素的取值范围为[-data_rank[axis], data_rank[axis]) 。
    - **updates** (Tensor) - 指定更新 `output` 赋值操作的Tensor，数据类型与 `data` 相同，shape同 `indices` 的shape一致。
    - **axis** (int) - 指定更新的轴。数据类型为int32或int64。只能是常量值。取值范围为[-data_rank, data_rank)。

    **输出：**

    Tensor，更新后的 `output` 的shape和类型与 `data` 相同。

    **异常：**

    - **TypeError** - `indices` 不是int32也不是int64 。
    - **ValueError** - `updates` 、 `indices` 和 `data` 中任意一者的秩小于1 。
    - **ValueError** - `updates` 的shape不等于 `indices` 的shape 。
    - **ValueError** - `updates` 的秩不等于 `data` 的秩。
    - **RuntimeError** - 当 `output` 和 `updates` 类型不一致，需要进行类型转换时，如果 `updates` 不支持转成参数 `output` 需要的数据类型，就会报错。
