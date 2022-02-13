mindspore.nn.BleuScore
==================

.. py:class:: mindspore.nn.BleuScore(n_gram=4, smooth=False)

    计算具有一个或多个引用的机器翻译文本的BLEU分数。

    **参数：** 

    - **n_gram** (int) - n_gram的取值范围为1~4。默认值：4。

    - **smooth** (bool) - 是否采用平滑计算的方式。默认值：False。

    **异常：**

    - **ValueError** - `n_gram`的取值范围不在1~4之间。

    .. py:method:: clear()

        重置评估结果。

    .. py:method:: eval()

        计算BLEU分数。

        **返回：**

        numpy.ndarray，numpy类型的BLEU分数。

        **异常：**

        - **RuntimeError** - 调用该方法前没有先调用update方法。

    .. py:method:: update(*inputs)

        使用`candidate_corpus`和`reference_corpus`更新内部评估结果。

        **参数：** 

        - ***inputs** (tuple) - 输入`candidate_corpus`和`reference_corpus`。`candidate_corpus`和`reference_corpus`是一个列表。
          `candidate_corpus`是机器翻译语料库的迭代。`reference_corpus`是引用语料库的迭代。

        **异常：**

        - **ValueError** -  输入参数的数量不等于2。
        - **ValueError** -  `candidate_corpus`的长度与`reference_corpus`不同。