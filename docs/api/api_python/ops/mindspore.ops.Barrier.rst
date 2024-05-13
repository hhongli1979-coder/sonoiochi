mindspore.ops.Barrier
========================

.. py:class:: mindspore.ops.Barrier()

    同步多个进程。

    .. note::
        调用该算子后，该进程将会阻塞，直到其他所有该通信域的进程调用该算子

    参数：
        - **group** (str，可选) - 表示通信域。默认值： ``GlobalComm.WORLD_COMM_GROUP`` 。


    样例：

    .. note::
        .. include:: mindspore.ops.comm_note.rst

        该样例需要在多卡环境下运行。
    
    教程样例：
        - `分布式集合通信原语 - Barrier
          <https://www.mindspore.cn/docs/zh-CN/master/api_python/samples/ops/communicate_ops.html#barrier>`_