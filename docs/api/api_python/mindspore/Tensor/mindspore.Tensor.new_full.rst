mindspore.Tensor.new_full
=========================

.. py:method:: mindspore.Tensor.new_full(size, fill_value, *, dtype=None)

    返回一个shape为 `size` 、填充值是 `fill_value` 的Tensor。

    参数：
        - **size** (Union[int, tuple,] list]) - 输出Tensor的shape。
        - **fill_value** (scalar) - 填充值。

    关键字参数：
        - **dtype** (mindspore.dtype, 可选) - 输出的数据类型。默认值： ``None`` ，返回的Tensor使用和 `self` 相同的数据类型。

    返回：
        Tensor，shape、填充值和dtype由输入定义。

    异常：
        - **TypeError** - 如果 `size` 不是一个int，或int的列表/元组。
