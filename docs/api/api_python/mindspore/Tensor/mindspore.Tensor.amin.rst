mindspore.Tensor.amin
=====================

.. py:method:: mindspore.Tensor.amin(axis=None, keepdims=False, *, initial=None, where=None)

    默认情况下，移除输入所有维度，返回 `self` 中的最小值。也可仅缩小指定维度 `axis` 大小至1。 `keepdims` 控制输出和输入的维度是否相同。

    .. note::
        Tensor类型的 `axis` 仅用作兼容旧版本，不推荐使用。

    参数：
        - **axis** (Union[int, tuple(int), list(int), Tensor]) - 要减少的维度。默认值： ``None`` ，缩小所有维度。只允许常量值。假设 `input` 的秩为r，取值范围[-r,r)。
        - **keepdims** (bool) - 如果为 ``True`` ，则保留缩小的维度，大小为1。否则移除维度。默认值： ``False`` 。

    关键字参数：
        - **initial** (scalar, 可选) - 输出元素的最大值。如果 `self` 为空，则该参数必须设置。默认值： ``None`` 。
        - **where** (Tensor[bool], 可选) - 表示是否需要将 `self` 中的原始值替换为 `initial` 值的Tensor。若为 ``True`` 则不替换，若为 ``False`` 则替换。 `where` 中为 ``False`` 的位置，必须提供对应的 `initial` 值。默认值： ``None`` ，表示 ``True`` 。

    返回：
        Tensor。

        - 如果 `axis` 为 ``None`` ，且 `keepdims` 为 ``False`` ，则输出一个零维Tensor，表示输入Tensor中所有元素的最小值。
        - 如果 `axis` 为int，取值为1，并且 `keepdims` 为 ``False`` ，则输出的shape为 :math:`(x_0, x_2, ..., x_R)` 。
        - 如果 `axis` 为tuple(int)或list(int)，取值为(1, 2)，并且 `keepdims` 为 ``False`` ，则输出Tensor的shape为 :math:`(x_0, x_3, ..., x_R)` 。
        - 如果 `axis` 为一维Tensor，例如取值为[1, 2]，并且 `keep_dims` 为 ``False`` ，则输出Tensor的shape为 :math:`(x_0, x_3, ..., x_R)` 。

    异常：
        - **TypeError** - `axis` 不是以下数据类型之一：int、tuple、list或Tensor。
        - **TypeError** - `keepdims` 不是bool类型。
        - **ValueError** - `axis` 超出范围。

    .. py:function:: mindspore.Tensor.amin(dim=(), keepdim=False)

    计算输入Tensor中指定 `dim` 维度上所有元素的最小值，并根据 `keepdim` 参数决定是否保留该维度。

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **dim** (Union[int, tuple(int), list(int)], 可选) - 需要规约的维度，数值在 `[-len(self.shape), len(self.shape) - 1]` 之间，
        输入为 `()` 时规约所有维度，默认值： ``()``。
        - **keepdim** (bool, 可选) - 输出张量是否保留维度 `dim`，默认值： ``False``。

    返回：
        Tensor，数据类型与 `self` 一致，shape根据输入 `dim` 和 `keepdim` 的数值而变化。

        - 如果 `dim` 为 `()`，并且 `keepdim` 为 `False`，则输出为一个零维Tensor，表示输入 `self` 中所有元素最小值。
        - 如果 `dim` 为 `1`，并且 `keepdim` 为 `False`，则输出shape为 :math:`(self.shape[0], self.shape[2], ..., self.shape[n])`。
        - 如果 `dim` 为 `(1, 2)`，并且 `keepdim` 为 `False`，则输出shape为 :math:`(self.shape[0], self.shape[3], ..., self.shape[n])`。
    
    异常：
        - **TypeError** - `dim` 不是int或tuple(int)或list(int)。
        - **TypeError** - `keepdim` 不是bool类型。
        - **ValueError** - `dim` 中任意元素的数值不在 `[-len(self.shape), len(self.shape) - 1]` 之间。
        - **RuntimeError** - `dim` 中任意元素重复。
