mindspore.Tensor.signbit
========================

.. py:method:: mindspore.Tensor.signbit()

    判断每个元素的符号，如果元素值小于0则对应输出的位置为True，否则为False。

    返回：
        Tensor，shape与 `self` 相同，数据类型为bool。

    异常：
        - **TypeError** - 如果 `self` 不是Tensor。
