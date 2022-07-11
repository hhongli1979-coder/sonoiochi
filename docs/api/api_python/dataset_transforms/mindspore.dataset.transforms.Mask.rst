mindspore.dataset.transforms.Mask
=================================

.. py:class:: mindspore.dataset.transforms.Mask(operator, constant, dtype=mstype.bool_)

    用指定条件对输入Tensor的每一个元素进行判断，符合条件的元素标记为True，否则为False。得到一个掩膜（用于标记满足判别条件元素位置的）Tensor，并作为返回值输出。

    **参数：**

    - **operator** (:class:`mindspore.dataset.transforms.c_transforms.Relational`) - 关系操作符，可以取值为Relational.EQ、Relational.NE、Relational.LT、Relational.GT、Relational.LE、Relational.GE。以Relational.EQ为例，将找出Tensor中与 `constant` 相等的元素。
    - **constant** (Union[str, int, float, bool]) - 与输入Tensor进行比较的基准值。
    - **dtype** (:class:`mindspore.dtype`, 可选) - 生成的掩膜Tensor的数据类型，默认值：:class:`mindspore.dtype.bool_` 。

    **异常：**

    - **TypeError** - 参数 `operator` 类型不为 :class:`mindspore.dataset.transforms.c_transforms.Relational` 。
    - **TypeError** - 参数 `constant` 类型不为str、int、float或bool。
    - **TypeError** - 参数 `dtype` 类型不为 :class:`mindspore.dtype` 。
