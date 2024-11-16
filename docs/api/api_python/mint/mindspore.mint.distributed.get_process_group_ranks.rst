mindspore.mint.distributed.get_process_group_ranks
======================================================

.. py:function:: mindspore.mint.distributed.get_process_group_ranks(group=None)

    获取指定通信组中的进程，并将通信组中的进程编号以列表方式返回。

    参数：
        - **group** (str，可选) - 通信所使用的通信组。默认值:None。为None时，在Ascend上将使用 ``hccl_world_group`` 。

    返回：
        List (List[int]) - 指定通信组中的进程编号列表。

    异常：
        - **TypeError** - `group` 不是字符串。
        - **RuntimeError** - 如果目标设备无效，或者后端无效，或者分布式初始化失败。

    样例：

    .. note::
        .. include:: mindspore.mint.comm_note.rst