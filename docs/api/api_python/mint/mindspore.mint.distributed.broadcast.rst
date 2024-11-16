mindspore.mint.distributed.broadcast
=====================================

.. py:function:: mindspore.mint.distributed.broadcast(tensor, src=0, group=None, async_op=False)

    对输入数据整组广播。

    .. note::
        集合中的所有进程的Tensor的shape和数据格式必须相同。
        当前支持PyNative模式，不支持Graph模式。

    参数：
        - **tensor** (Tensor) - 待广播或接收广播的Tensor。Tensor的shape为 :math:`(x_1, x_2, ..., x_R)` 。
        - **src** (int，可选) - 表示发送源的进程编号。只有该进程会广播张量。默认值：0。
        - **group** (str，可选) - 通信所使用的通信组。默认值:None。为None时，在Ascend上将使用 ``hccl_world_group`` 。
        - **async_op** (bool, 可选) - 本算子是否是异步算子。默认值： ``False`` 。

    返回：
        CommHandle，若 `async_op` 是True，CommHandle是一个异步工作句柄。若 `async_op` 是False，CommHandle将返回None。

    异常：
        - **TypeError** - `src`不是int， `group` 不是str或  `async_op` 不是bool。
        - **RuntimeError** - 如果目标设备无效，或者后端无效，或者分布式初始化失败。

    样例：

    .. note::
        .. include:: mindspore.mint.comm_note.rst

        该样例需要在2卡环境下运行。
