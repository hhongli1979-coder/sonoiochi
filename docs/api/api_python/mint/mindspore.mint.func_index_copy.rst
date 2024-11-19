mindspore.mint.index_copy
============================

.. py:function:: mindspore.mint.index_copy(input, dim, index, source)

    将张量的元素复制到自身张量中，方法是按 `index` 中给定的顺序选择索引。

    张量的 `dim` 维度必须与 `index` 的长度相同（ `index` 必须是一个向量），并且其他所有维度必须与自身相匹配，否则将引发错误。

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    .. note::
        如果 index 包含重复的条目，张量中的多个元素将被复制到自身的相同索引位置。结果是非确定性的，因为它取决于最后一次复制操作发生的顺序。
        
    参数：
        - **input** (Tensor) - 输入Tensor。
        - **dim** (int) - 根据索引进行选择的维度。
        - **index** (Tensor) - 包含索引的一维Tensor。
        - **source** (Tensor) - 包含替换值的Tensor。

    返回：
        Tensor，数据类型与输入 `input` 相同。

    异常：
        - **TypeError** - `input` 或 `index` 的类型不是Tensor。
        - **TypeError** - `dim` 的类型不是int。
        - **ValueError** - `dim` 值超出范围[-input.ndim, input.ndim - 1]。
        - **ValueError** - `index` 不是一维Tensor。