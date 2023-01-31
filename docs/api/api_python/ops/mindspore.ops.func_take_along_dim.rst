mindspore.ops.take_along_dim
============================

.. py:function:: mindspore.ops.take_along_dim(input, indices, axis)

    通过匹配一维索引和数据切片从输入数组中获取值。

    遍历索引和数据数组中沿指定轴定向的匹配一维切片，并使用前者在后者中查找值。这些切片可以是不同的长度。

    参数：
        - **input** (Tensor) - 输入shape为 :math:`(Ni…, M, Nk…)` 的Tensor。
        - **indices** (Tensor) - 输入shape为 :math:`(Ni…, J, Nk…)` 的Tensor，作为 `input` 的每个一维切片的索引。`indices` 维度必须和 `input` 一致。但 `Ni` 和 `Nj` 的维度只需要针对 `input` 进行广播。
        - **axis** (int) -  沿一维切片的轴。如果 `axis` 为None，输入的Tensor在选取切片前将会被展平。

    返回：
        Tensor，shape为 :math:`(Ni…, J, Nk…)`，索引的结果。

    异常：
        - **ValueError** - `input` 和 `indices` 维度不一致。
        - **TypeError** - `input` 不是Tensor。