mindspore.Tensor.new_ones
==========================

.. py:method:: mindspore.Tensor.new_ones(size, *, dtype=None)

    返回一个大小为 `size` 的Tensor，填充值为1。默认情况下，返回的Tensor和 `self` 具有相同的数据类型。

    参数：
        - **size** (Union[tuple, list, int]) - 使用tuple, list或int定义输出的Tensor的shape。

    关键字参数：
        - **dtype** (mindspore.dtype, 可选) - 输出的Tensor的数据类型。默认值：None，输出的Tensor和`self`具有相同的数据类型。

    返回：
        Tensor，shape和dtype由输入定义，填充值为1。

    异常：
        - **TypeError** - 如果 `size` 不是一个int，或int的列表/元组。
