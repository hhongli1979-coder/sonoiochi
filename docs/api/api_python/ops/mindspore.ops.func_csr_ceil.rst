mindspore.ops.csr_ceil
=======================

.. py:function:: mindspore.ops.csr_ceil(x: CSRTensor)

    对CSRTensor中的元素向上取整。

    .. math::
        out_i = \lceil x_i \rceil = \lfloor x_i \rfloor + 1

    参数：
        - **x** (CSRTensor) - Ceil的输入。其数据类型为float16或float32。

    返回：
        CSRTensor，shape与 `x` 相同。

    异常：
        - **TypeError** - `x` 不是CSRTensor。
        - **TypeError** - `x` 的数据类型既不是float16也不是float32。
