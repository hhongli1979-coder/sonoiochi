mindspore.experimental.es.ESEmbeddingSmallTableLookup
=========================================================

.. py:class:: mindspore.experimental.es.ESEmbeddingSmallTableLookup(name, rank_id, rank_size, small_table_to_variable)

    提供小表特征值keys的查询功能。

    .. warning::
        这是一个实验性的EmbeddingService接口

    参数：
        - **name** (str) - 小表名字。
        - **rank_id** (int) - table_id对应那张表的EsInitializer对象，推理时可为None。
        - **rank_size** (int) - table_id对应那张表的插入数据的维度大小。
        - **small_table_to_variable** (dict[str, parameter]) - 查询的keys的数量。

    输入：
        - **ids_list** (Tensor) - 小表特征keys。
