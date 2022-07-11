mindspore.dataset.transforms.Unique
===================================

.. py:class:: mindspore.dataset.transforms.Unique()

    对输入Tensor进行去重运算，每次只支持处理Tensor内的一列数据。

    Unique将返回3个Tensor: 运算结果Tensor，索引Tensor，计数Tensor。

    - 运算结果Tensor包含输入Tensor去重后的元素，顺序与输入张量内每个元素出现的先后顺序一致。
    - 索引Tensor使用去重后（运算结果Tensor内）每个元素的下标表达输入Tensor内的每个元素。
    - 计数Tensor记录了运算结果Tensor的每个元素在输入Tensor内出现的次数。

    .. note:: 需要在 `batch` 操作之后调用该运算。

    **异常：**

    - **RuntimeError** - 当输入的Tensor具有两列。

