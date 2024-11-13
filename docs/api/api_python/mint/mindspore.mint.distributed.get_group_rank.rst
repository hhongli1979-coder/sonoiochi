mindspore.mint.distributed.get_group_rank
==============================================

.. py:function:: mindspore.mint.distributed.get_group_rank(group, global_rank)

    由通信集群中的全局设备序号获取指定用户通信组中的rank ID。

    .. note::
        - `get_group_rank` 方法应该在 `init` 方法之后使用。

    参数：
        - **global_rank** (`int`) - 通信集群内的全局rank ID。
        - **group** (`str`) - 指定通信组实例（由 `new_group` 方法创建）的名称。

    返回：
        当前通信组内的rank_ID，数据类型为int。

    异常：
        - **TypeError** - 在参数 `global_rank` 不是数字或参数 `group` 不是字符串时抛出。
        - **RuntimeError** - `HCCL` 服务不可用时，或者使用了MindSpore的GPU或CPU版本。

    样例：

    .. note::
        .. include:: mindspore.mint.comm_note.rst