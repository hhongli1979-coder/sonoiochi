mindspore.Tensor.splitv
======================

.. py:method:: mindspore.Tensor.splitv(size_splits, split_dim, num_split)

    根据指定的维度和分割数量以及大小对Tensor进行分割。

    Tensor将沿着分割维度的，被分割为由`size_splits`确定shape的子Tensor。且要求 `self.shape(split_dim)` 与 `size_splits`的和相等。

    Tensor的shape是 :math:`(x_1, x_2, ..., x_M, ..., x_R)`。Tensor的秩是`R`。设给定的`split_dim`为`M`，并且:math:`-R \le M < R`。
    设给定的`num_split`为`N`，给定的`size_splits`为:math:`(x_{m_1}, x_{m_2}, ..., x_{m_N})`，:math:`x_M=\sum_{i=1}^Nx_{m_i}`。
    输出是Tensor对象的列表，对于第math:`i`个张量，它的shape是:math:`(x_1, x_2, ..., x_{m_i}, ..., x_R)`，:math:`x_{m_i}`是第:math:`i`个张量的
    第:math:`M`维。所以，输出Tensor的shape是

    .. math::

        ((x_1, x_2, ..., x_{m_1}, ..., x_R), (x_1, x_2, ..., x_{m_2}, ..., x_R), ...,
            (x_1, x_2, ..., x_{m_N}, ..., x_R))

    参数：
        - **size_splits** (Union[tuple, list]) - 包含每一个沿着切分轴输出张量大小的列表。它们的和必须和沿着`split_dim`维度的大小相同。可以包含一个
            -1，表示该维度可以被推算出来。
        - **split_dim** (int) - 指定分割维度。
        - **num_split** (int) - 指定分割数量。其值为正整数。

    返回：
        tuple[Tensor]，`num_split`个Tensor的元组，shape为:math:`((x_1, x_2, ..., x_{m_1}, ..., x_R),
            (x_1, x_2, ..., x_{m_2}, ..., x_R), ..., (x_1, x_2, ..., x_{m_N}, ..., x_R))`, :math:`x_M=\sum_{i=1}^Nx_{m_i}`。
            数据类型与Tensor相同。

    异常：
        - **TypeError** - `size_splits`不是元组或者列表。
        - **TypeError** - `size_splits`的元素不是整数类型。
        - **TypeError** - `split_dim`或者`num_split`不是整数类型。
        - **ValueError** - `size_splits`的元素数量不等于`num_split`。
        - **ValueError** - `size_splits`的元素和不等于`split_dim`对应维度的数。
        - **ValueError** - `split_dim`超出了`[-len(input_x.shape), len(input_x.shape))`范围。
        - **ValueError** - `num_split`小于等于0。