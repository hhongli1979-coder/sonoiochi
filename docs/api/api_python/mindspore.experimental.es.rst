mindspore.experimental.es
==============================

实验性模块。

实验性EmbeddingService
------------------------------

ES：EmbeddingService可支持大Embedding的模型训练和推理，为训练和推理提供统一的Embedding管理，存储和计算的能力。

.. note::
    此特性功能当前仍在演进优化中，只支持910B。

.. py:class:: mindspore.experimental.es.EmbeddingService()

    创建一个EmbeddingService对象的实例，目前特性只能创建一个对象。

    .. note::此接口需要先调用 `mindspore.communication.init()` 完成动态组网后才能生效。

    异常：
        - **ValueError** - 实例化对象的时候，会读取环境变量：ESCLUSTER_CONFIG_PATH，需要读取对应json文件中PS和worker节点的配置信息。

    .. py:method:: embedding_init(name, init_vocabulary_size, embedding_dim, max_feature_count=None,
                       initializer=Uniform(scale=0.01), embedding_type="PS", ev_option=None, multihot_lens=None,
                       optimizer=None, allow_merge=False, optimizer_param=None, mode="train"):

        大小表的初始化接口。

        参数：
            - **name** (string) - 表名。
            - **init_vocabulary_size** (int) - 初始化表的大小。
            - **embedding_dim** (int) - 表中插入数据的维度大小。
            - **max_feature_count** (int) - 每次查询的keys的数量。
            - **initializer** (Initializer) - 表的初始化策略，默认为Uniform。
            - **embedding_type** (string): 生成embedding表的类型，可配置参数["PS", "data_parallel"]， PS表示初始化大表，data_parallel表示初始化小表.
            - **ev_option** (EmbeddingVariableOption) - 大表的一些属性，为EmbeddingVariableOption对象。
            - **multihot_lens** (int) - 小表的属性，只有allow_merge使能之后才用，当前不支持。
            - **optimizer** (string) - 大表，训练场景下优化器的类型，每张大表不能共用优化器，当前只支持Adam，Ftrl，SGD和RMSProp。
            - **allow_merge** (bool) - 小表的属性，表示是否进行小表合并，当前不支持。
            - **optimizer_param** (float) - 优化器参数，表示initial_accumulator_value。
            - **mode** (string) - 网络运行模式，可配置参数["train", "predict", "export"]。

        返回：
            如果初始化小表，返回小表的dict信息。
            如果初始化大表，返回EmbeddingServiceOut对象，包含5个参数：table_id_dict, es_initializer, es_counter_filter, es_padding_keys, es_completion_keys。

            - table_id_dict(dict)，表名和table_id的键值对。
            - es_initializer(dict)，table_id和EsInitializer的键值对。
            - es_counter_filter(dict)，table_id和准入条件的键值对。
            - es_padding_keys(dict)，table_id和padding key条件的键值对。
            - es_completion_keys(dict)，table_id和completion ket的键值对。

        异常：
            - **ValueError** - 如果未设置 `name` ， `init_vocabulary_size` ， `embedding_dim`， `max_feature_count` 。
            - **ValueError** - 如果 `name` ， `init_vocabulary_size` ， `embedding_dim`， `max_feature_count` 类型不匹配。
            - **ValueError** - 如果 `init_vocabulary_size` ， `embedding_dim` ， `max_feature_count` 值小于等于0，或 `init_vocabulary_size` 值大于2147483647。
            - **ValueError** - 如果大表个数超过1024。
            - **ValueError** - 如果 `optimizer` 不属于["adam", "adagrad", "adamw", "ftrl", "sgd", "rmsprop"]。
            - **TypeError** - 如果 `initializer` 不是EsInitializer对象，或者不属于["TruncatedNormal", "Uniform", "Constant"]。

    .. py:method:: padding_param(padding_key, mask=True, mask_zero=False)

        为特定大表设置padding策略：识别序列特征的padding值，自动填充默认key值。

        参数：
            - **padding_key** (int) - padding的值，必须是真实合法的hash key。
            - **mask** (bool) - 是否更新padding key，设置为false则不更新。
            - **mask_zero** (bool) - 是否更新key==0的值。

        返回：
            PaddingParamsOption对象。

        异常：
            - **TypeError** - 如果入参类型不匹配。

    .. py:method:: completion_key(completion_key, mask=True)

        为特定大表设置completion策略： 支持自定义默认value且不参与训练。

        参数：
            - **completion_key** (int) - completion key取值。
            - **mask** (bool) - 是否更新completion key，设置为false则不更新。

        返回：
            CompletionKeyOption对象。

        异常：
            - **TypeError** - 如果入参类型不匹配。

    .. py:method:: counter_filter(filter_freq, default_key=None, default_value=None)

        为特定大表设置准入策略：未达到频率门槛的特征设置为默认key或默认value。

        .. note::
            此功能仅支持训练模式。如果训练时使用了特征准入，而后执行推理，对于某些key查询不到的情况，当前支持使用default_vlaue进行设置。

        参数：
            - **filter_freq** (int) - 特征准入的频率门槛值。
            - **default_key** (int) - 未达到门槛特征的key，在查询是返回default_key对应的特征值。
            - **default_value** (int/float) - 未达到门槛特征的key，在查询时返回embedding_dim长度的default_value作为其特征值。

        返回：
            CounterFilter对象。

        异常：
            - **TypeError** - 如果 `filter_freq` 类型不是int。
            - **ValueError** - 如果 `filter_freq` 小于0。
            - **ValueError** - 如果 `default_key` 和 `default_value` 都是None。
            - **ValueError** - 如果 `default_key` 和 `default_value` 都不是None。
            - **TypeError** - 如果 `default_key` 是None，且 `default_value` 不是int或float。
            - **TypeError** - 如果 `default_value` 是None，且 `default_key` 不是int。

    .. py:method:: evict_option(steps_to_live)

        为特定大表设置被动淘汰策略：将在steps步数内都没出现过的特征key从hash表中删除。

        参数：
            - **steps_to_live** (int) - 特征key设置的淘汰存活步数。

        返回：
            EvictOption对象。

        异常：
            - **TypeError** - 如果入参类型不匹配。
            - **ValueError** - 如果 `steps_to_live` 小于等于0。


    .. py:method:: embedding_variable_option(filter_option=None, padding_option=None, evict_option=None, completion_option=None, storage_option=None, feature_freezing_option=None, communication_option=None)

        每个大表的所有属性配置合集。

        参数：
            - **filter_option** (CounterFilter) - filter属性。
            - **padding_option** (PaddingParamsOption) - padding key属性。
            - **evict_option** (EvictOption) - evict属性。
            - **completion_option** (CompletionKeyOption) - completion key属性。
            - **storage_option** (None) - 预留属性，当前不支持。
            - **feature_freezing_option** (None) - 预留属性，当前不支持。
            - **communication_option** (None) - 预留属性，当前不支持。

        返回：
            EmbeddingVariableOption对象，作为embedding_init的ev_option入参。

        异常：
            - **TypeError** - 如果入参类型不匹配。
            - **ValueError** - 如果 `steps_to_live` 小于等于0。

    .. py:method:: embedding_ckpt_export(file_path， trainable_var)

        导出每张大表的embedding table和优化器参数，及小表的embedding tale。

        .. note::
            此功能只支持rank 0执行。针对大表，在导出之前需要先从evict_option获取每张表对应的被动淘汰条件，再作为入参传给导出接口。

        参数：
            - **file_path** (string) - 存放ckpt的地址，最后一个字符不能为 ``/``。
            - **trainable_var** (list[parameter]) - 存放所有小表的parameter信息。

        返回：
            EmbeddingComputeVarExport算子的返回值及小表的导出结果。

    .. py:method:: embedding_table_export(file_path， trainable_var)

        导出每张大表的embedding table信息，及小表的embedding tale。

        .. note::
            此功能只支持rank 0执行。

        参数：
            - **file_path** (string) - 存放table表的地址，最后一个字符不能为 ``/``。
            - **trainable_var** (list[parameter]) - 存放所有小表的parameter信息。

        返回：
            EmbeddingTableExport算子的返回值，及小表的embedding tale。

    .. py:method:: embedding_ckpt_import(file_path)

        将指定路径下所有embedding table和优化器的相关参数导入到内存中。

        参数：
            - **file_path** (string) - 存放ckpt的地址，最后一个字符不能为 ``/``。

        返回：
            EmbeddingComputeVarImport算子的返回值及小表导入结果。

    .. py:method:: embedding_table_import(file_path)

        将指定路径下所有embedding table导入到内存中。

        参数：
            - **file_path** (string) - 存放table表的地址，最后一个字符不能为 ``/``。

        返回：
            EmbeddingTableImport算子的返回值及小表导入结果。

    .. py:method:: embedding_evict(steps_to_live)

        为所有大表使能主动淘汰，step阈值为steps_to_live。

        参数：
            - **steps_to_live** (int) - 特征key设置的淘汰存活步数。

        返回：
            EmbeddingTableEvict算子的返回值。

    .. py:method:: init_table()

        为小表初始化相应的参数。

        返回：
            所有已初始化的小表信息，类型：dict，key为每张小表的名字，value为初始化的parameter。

.. py:class:: mindspore.experimental.es.EsEmbeddingLookup(nn.Cell)

    提供大表特征值keys的查询功能。

    .. py:method:: init(table_id, es_initializer, embedding_dim, max_key_num, optimizer_mode=None, optimizer_params=None, es_filter=None, es_padding_key=None, es_completion_key=None)

        初始化生成大表embedding的一系列参数。

        参数：
            - **table_id** (int) - table id值。
            - **es_initializer** (EsInitializer) - table_id对应那张表的EsInitializer对象，推理时可为None。
            - **embedding_dim** (int) - table_id对应那张表的插入数据的维度大小。
            - **max_key_num** (int) - 查询的keys的数量。
            - **optimizer_mode** (string) - 优化器类型。
            - **optimizer_params** (tuple[float]) - 优化器参数。
            - **es_filter** (CounterFilter) - table_id对应那张表的特征准入属性。
            - **es_padding_key** (PaddingParamsOption) - table_id对应那张表的padding_key属性。
            - **es_completion_key** (CompletionKeyOption) - table_id对应那张表的completion_key属性。

    .. py:method:: construct(keys, actual_keys_input=None, unique_indices=None, key_count=None)

        对每个大表的keys，按对应的查询方法进行embedding的计算。

        参数：
            - **keys** (Tensor) - 大表特征keys。
            - **actual_keys_input** (Tensor) - 大表特征keys的所有唯一元素组成的Tensor。
            - **unique_indices** (Tensor) - 大表特征keys每个元素在actual_keys_input中的索引值。
            - **key_count** (Tensor) - actual_keys_input每个元素在大表特征keys的计数值。

        返回：
            Tensor类型，返回每个特征值keys的embedding查询结果。

.. py:class:: mindspore.experimental.es.ESEmbeddingSmallTableLookup(nn.Cell)

    提供小表特征值keys的查询功能。

    .. py:method:: init(name, rank_id, rank_size, small_table_to_variable)

        初始化生成小表embedding的一系列参数。

        参数：
            - **name** (string) - 小表名字。
            - **rank_id** (int) - table_id对应那张表的EsInitializer对象，推理时可为None。
            - **rank_size** (int) - table_id对应那张表的插入数据的维度大小。
            - **small_table_to_variable** (dict[string, parameter]) - 查询的keys的数量。

    .. py:method:: construct(ids_list)

        对每个小表的keys，先进行hash到非hash的映射，再进行embedding的计算。

        参数：
            - **ids_list** (Tensor) - 小表特征keys。

        返回：
            Tensor类型，返回每个特征值keys的embedding查询结果。

.. automodule:: mindspore.experimental.es
    :members:
