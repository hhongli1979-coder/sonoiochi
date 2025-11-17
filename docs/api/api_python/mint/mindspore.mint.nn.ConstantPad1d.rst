mindspore.mint.nn.ConstantPad1d
===============================

.. py:class:: mindspore.mint.nn.ConstantPad1d(padding, value)

    根据 `padding` 和 `value` 对输入 tensor 的最后一维进行一维常量填充。

    更多参考详见 :func:`mindspore.mint.nn.functional.pad`。

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **padding** (Union[int, tuple[int], list[int]]) - 指定填充大小。若为int，则最后一维两侧填充相同的元素个数。若为长度为2的tuple/list，则依次表示最后一维左、右侧的填充数量。
        - **value** (Union[int, float]) - 指定填充所用的常量值。

    输入：
        - **input** (Tensor) - 输入 tensor，shape为 :math:`(N, *)`，其中 :math:`*` 表示任意附加维度。

    输出：
        Tensor，填充后的 tensor，数据类型与输入 `input` 相同。

    异常：
        - **ValueError** - `padding` 含有负数。
        - **ValueError** - `padding` 是tuple/list且长度与 tensor 维度不匹配。
