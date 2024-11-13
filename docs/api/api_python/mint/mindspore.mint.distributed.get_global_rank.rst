mindspore.mint.distributed.get_global_rank
=============================================

.. py:function:: mindspore.mint.distributed.get_global_rank(group, group_rank)

    由指定通信组中的设备序号获取通信集群中的全局设备序号。

    .. note::
        - `get_global_rank` 方法应该在 `init_process_group` 方法之后使用。

    参数：
        - **group** (str) - 传入的通信组名称，通常由 `new_group` 方法创建。
        - **group_rank** (int) - 通信组内的设备序号。

    返回：
        int，通信集群中的全局设备序号。

    异常：
        - **TypeError** - 参数 `group` 不是字符串或参数 `group_rank` 不是数字。
        - **RuntimeError** - `HCCL` 服务不可用时，或者使用了MindSpore的GPU或CPU版本。

    样例：

    .. note::
        .. include:: mindspore.mint.comm_note.rst