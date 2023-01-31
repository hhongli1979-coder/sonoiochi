mindspore.ops.tensordot
=======================

.. py:function:: mindspore.ops.tensordot(a, b, axes=2)

    Tensor `a` 和 `b` 之间任意轴上的缩并运算。
    沿着 `axes` 给定的多个轴对两个张量对应元素的乘积进行加和操作。
    必须为 `a` 和 `b` 指定相同数量的轴，并且值必须在 `a` 和 `b` 的数量范围内。
    两个输入中所选的轴也必须匹配。

    参数：
        - **a** (Tensor) - 左侧Tensor，数据类型为float16和float32。
        - **b** (Tensor) - 右侧Tensor，数据类型为float16和float32。
        - **axes** (Union[int, tuple(int), tuple(tuple(int)), list(list(int))]) - 指定a和b的轴。如果值为int值N，自动取 `a` 的shape最后N维，取 `b` shape的前N维，分别作为缩并轴。

    返回：
        Tensor，形状是(N + M)。其中N和M是两个输入中没有缩并的轴。

    异常：
        - **TypeError** - 如果 `a` 和 `b` 都不是Tensor。
        - **TypeError** - 如果 `axes` 不是int、tuple和list类型。
