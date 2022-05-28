mindspore.ops.scatter_add_with_axis
===================================

.. py:function:: mindspore.ops.scatter_add_with_axis(input_x, indices, updates, axis)

    根据指定更新值和输入索引通过加法运算更新输入数据的值。

    对于三维Tensor，输出为：

    .. code-block::

        input_x[indices[i][j][k]][j][k] += updates[i][j][k]  # if axis == 0

        input_x[i][indices[i][j][k]][k] += updates[i][j][k]  # if axis == 1

        input_x[i][j][indices[i][j][k]] += updates[i][j][k]  # if axis == 2

    **参数：**

    - **input_x** (Parameter) - scatter_add_with_axis的输入，维度大于等于1的Parameter。
    - **indices** (Tensor) - 指定赋值操作的索引，数据类型必须为mindspore.int32或mindspore.int64。每个索引元素的取值范围为[-input_x_rank[axis], input_x_rank[axis]) 。
    - **updates** (Tensor) - 指定更新 `input_x` 赋值操作的Tensor，数据类型与 `input_x` 相同，shape同 `indices` 的shape一致。
    - **axis** (int) - 指定更新的轴。数据类型为int32或int64。只能是常量值。取值范围为[-input_x_rank, input_x_rank)。

    **输出：**

    Tensor，更新后的 `input_x` 的shape和类型与输入的 `input_x` 相同。

    **异常：**

    - **TypeError** - `indices` 不是int32也不是int64 。
    - **ValueError** - `updates` 、 `indices` 和 `input_x` 中任意一者的秩小于1 。
    - **ValueError** - `updates` 的shape不等于 `indices` 的shape 。
    - **ValueError** - `updates` 的秩不等于 `input_x` 的秩。
    - **RuntimeError** - 当 `input_x` 和 `updates` 类型不一致，需要进行类型转换时，如果 `updates` 不支持转成参数 `input_x` 需要的数据类型，就会报错。
