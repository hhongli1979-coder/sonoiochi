mindspore.ops.ReduceScatter
===========================

.. py:class:: mindspore.ops.ReduceScatter

    聚合并且分发指定通信组中的张量。

    .. note::
        该算子的反向尚不支持，请继续关注更多内容。
        在集合的所有过程中，张量必须具有相同的形状和格式。
        在运行以下示例之前，用户需要预设环境变量。请检查
        `MindSpore官方网站 <https://www.mindspore.cn/docs/zh-CN/r1.8/api_python/mindspore.ops.html#communication-%E8%BF%90%E7%AE%97%E7%AC%A6>`_。

    参数：
        - **op**（str）- 指定用于元素的聚合操作，如SUM、MAX、AVG.默认值：ReduceOp.SUM。
        - **group**（str）- 要处理的通信组。默认值："GlobalComm.WORLD_COMM_group"。

    输入：
        tuple[Tensor]，与传入的network的输入一致。

    输入：
        传入的network的输出。

    异常：
        - **TypeError** - 如果`op`和`group`不是字符串。
        - **ValueError** - 如果输入的第一个维度不能被rank size整除。rank size是指通信组通信的卡数。
