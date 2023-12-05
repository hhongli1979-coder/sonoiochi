mindspore.ops.histogram
=========================

.. py:function:: mindspore.ops.histogram(input, bins, *, range=None, weight=None, density=False)

    计算输入Tensor中数值的直方图。

    参数：
        - **input** (Tensor) - 输入的Tensor。
        - **bins** (Union[int, Tensor]) - 如果 `bins` 是 int类型，则为给定范围 `range` 内等宽直方的数量，如果为一个序列，则为包括最右侧边缘的直方边缘的序列。

    关键字参数：
        - **range** (Union(tuple, float), 可选) - 直方图的下限和上限范围。如果未指定，`range` 默认为 ``input.min(), input.max()``。`input` 中超出 `range` 范围的值将被忽略。 `range` 的第一个元素必须小于或等于第二个元素。默认值： ``None``。
        - **weight** (Tensor, 可选) - 如果设定，`weight` 应与 `input` 具有相同的shape。如果 `density` 为 ``True``，则对 `weight` 进行归一化，以使得密度在该范围内的积分为1。默认值： ``None``。
        - **density** (bool, 可选) - 如果为 ``False``，结果将包含每个直方中的样本数。如果为 ``True``，则结果是直方处概率密度函数的值，经过标准化，使得范围内的积分为 1。默认值： ``False``。

    返回：
        (Tensor, Tensor)，直方图和条柱边的值。

    异常：
        - **TypeError** - `input` 不是Tensor。
        - **TypeError** - `bins` 不是Tensor或int。
        - **ValueError** - `如果 `bins` 为Tensor，但维度不是1。
        - **TypeError** - `range` 不是float或tuple。
        - **TypeError** - `density` 不是bool。
        - **ValueError** - `input` 和 `weight` shape不同。