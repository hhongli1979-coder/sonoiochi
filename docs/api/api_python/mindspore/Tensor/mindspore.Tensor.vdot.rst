mindspore.Tensor.vdot
=====================

.. py:method:: mindspore.Tensor.vdot(other)

    计算 `self` 和 `other` 两个1DTensor的点积。

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **other** (Tensor) - 点积的第二个输入，须为1D。

    返回：
        Tensor，shape是[]，类型与 `self` 一致。

    异常：
        - **TypeError** - `other` 的数据类型不是tensor。
        - **TypeError** - `self` 或 `other` 的数据类型不是float16、float32、或bfloat16。
        - **RuntimeError** - `self` 和 `other` 的数据类型不一致。
        - **RuntimeError** - `self` 和 `other` 的shape不一致。
        - **RuntimeError** - `self` 或 `other` 不是1D。
