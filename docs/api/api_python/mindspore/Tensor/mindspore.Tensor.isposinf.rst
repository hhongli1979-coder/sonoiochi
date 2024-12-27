mindspore.Tensor.isposinf
=========================

.. py:method:: mindspore.Tensor.isposinf()

    逐元素判断是否是正无穷。

    .. warning::
        - 这是一个实验性API，后续可能修改或删除。
        - 对于Ascend，仅支持 Atlas A2 训练系列产品。

    返回：
        Tensor，shape与输入shape相同，对应 `self` 元素为正无穷的位置是 ``True`` ，反之为 ``False`` 。
