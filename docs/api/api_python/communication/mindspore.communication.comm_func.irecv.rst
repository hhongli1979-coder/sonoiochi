mindspore.communication.comm_func.irecv
=======================================

.. py:function:: mindspore.communication.comm_func.irecv(tensor, src=0, group=GlobalComm.WORLD_COMM_GROUP, tag=0)

    发送张量到指定线程。

    .. note::
        Send 和 Receive 算子需组合使用，且有同一个`sr_tag`。
        输入的`tensor`的shape和dtype将用于接收张量，但`tensor`的数据值不起作用。
        当前支持Pynative模式，不支持Graph模式。

    参数：
        - **tensor** (Tensor) - 输入Tensor。Tensor的shape为 :math:`(x_1, x_2, ..., x_R)` 。
            输入的`tensor`的shape和dtype将用于接收张量，但`tensor`的数据值不起作用。
        - **src** (int，可选) - 表示发送源的进程编号。只会接收来自源进程的张量。
        - **group** (str，可选) - 表示通信域。默认值： ``GlobalComm.WORLD_COMM_GROUP`` 。
        - **tag** (int，可选) - 用于区分发送、接收消息的标签。该消息将被接收来自相同`sr_tag`的Send发送的张量。

    异常：
        - **TypeError** - src不是int或group不是str。
        - **ValueError** - 如果该线程的rank id 大于通信组的rank size。

    .. note::
        .. include:: ../ops/mindspore.ops.comm_note.rst

        该样例需要在多卡环境下运行。
