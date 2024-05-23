mindspore.ops.CollectiveGather
========================

.. py:class:: mindspore.ops.CollectiveGather(dest_rank=0, group=GlobalComm.WORLD_COMM_GROUP)

    对各卡的输入数据进行聚合。

    .. note::
        操作会将每张卡的输入Tensor的第0维度上进行拼接，发送到对应卡上

    参数：
        - **src_rank** (int) - 表示发送源的进程编号。除发送数据的进程外，存在于所有进程中。
        - **group** (str，可选) - 表示通信域。默认值： ``GlobalComm.WORLD_COMM_GROUP`` 。

    输入：
        - **input_x** (Tensor) - Tensor的shape为 :math:`(x_1, x_2, ..., x_R)` 。

    输出：
        Tensor，Tensor第0维等于各输入数据第0维的累加，其他shape维度相同
            即 :math:`(\sum x_1, x_2, ..., x_R)` 。内容取决于 `src_rank` device的数据。


    样例：

    .. note::
        .. include:: mindspore.ops.comm_note.rst

        该样例需要在多卡环境下运行。
