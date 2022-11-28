mindspore.dataset.text.Truncate
===============================

.. py:class:: mindspore.dataset.text.Truncate(max_seq_len)

    截断输入序列，使其不超过最大长度。

    参数：
        - **max_seq_len** (int) - 最大截断长度。

    异常：
        - **TypeError** - 如果 `max_seq_len` 的类型不是int。
        - **ValueError** - 如果 `max_seq_len` 的值小于或等于0。
        - **RuntimeError** - 如果输入序列的数据类型不是 bool， int， float， double 或者 str。
