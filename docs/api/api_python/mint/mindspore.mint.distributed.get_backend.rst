mindspore.mint.distributed.get_backend
==========================================

.. py:function:: mindspore.mint.distributed.get_backend(group=None)

    在指定通信组中获取当前分布式后端的名称。

    .. note::
        - 当前仅支持一种后端类型。

    参数：
        - **group** (str，可选) - 通信所使用的通信组。默认值:None。为None时，返回 ``"hccl"`` 。

    返回：
        str，分布式后端的名称。

    样例：

    .. note::
        .. include:: mindspore.mint.comm_note.rst