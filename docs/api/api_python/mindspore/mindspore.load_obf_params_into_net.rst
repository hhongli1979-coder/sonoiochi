mindspore.obfuscate_ckpt
=========================

.. py:function:: load_obf_params_into_net(network, target_modules, obf_ratios, obf_config, data_parallel_num=1, **kwargs)

    根据用户配置的混淆策略，对模型结构进行修改，并将混淆态CKPT加载到模型中。

    参数：
        - **network** (nn.Cell) - 待混淆模型。
        - **target_modules** (list[str]) - 待混淆算子路径(将在2025/08/30后废弃)。
        - **obf_ratios** (Tensor) - 解混淆系数(将在2025/08/30后废弃)。
        - **obf_config** (dict) - 混淆策略。

          - **obf_metadata_config** (list[dict]) - 混淆元数据生成策略。list中每个dict元素的配置方法如下：

            - **name** (str) - 混淆元数据名称，如需指定元数据对应的模型层数，名称中需包含${layer}。
            - **layers** (list[int]) - 混淆的模型层数，该参数生效的前提是name中需包含${layer}描述。
            - **shape** (list[int]) - 混淆元数据的shape大小。
            - **type** (str) - 混淆元数据的类型，当前支持随机重排（rearrange），随机矩阵（random）。
            - **save_metadata** (bool) - 混淆元数据是否需要保存。
            - **metadata_op** (str) - 保存前对混淆元数据的处理。

          - **weight_obf_config** (list[dict]) - 参数混淆策略。list中每个dict元素的配置方法如下：

            - **target** (str) - 需要混淆的参数名，支持使用${layer}替代实际模型层数。
            - **layers** (list[int]) - 混淆的模型层数，该参数生效的前提是target中需包含${layer}描述。
            - **weight_obf_ops** (list[dict]) - 参数混淆算子设置。list中每个dict元素的配置方法如下：

              - **name** (str) - 混淆算子类型。
              - **input_x** (str) - 算子输入input_x的名称。
              - **input_y** (str) - 算子输入input_y的名称。
              - **transpose_a** (bool) - 是否需要对input_x进行转置。
              - **transpose_b** (bool) - 是否需要对input_y进行转置。

          - **network_obf_config** (list[dict]) - 网络结构修改策略。list中每个dict元素的配置方法如下：

            - **module** (str) - 目标算子路径。
            - **target** (str) - 目标算子名。
            - **insert_new_input** (list[dict]) - 对包含目标算子的nn.cell类的construct函数增加的输入信息。

              - **name** (str) - 新增的输入名称。

            - **insert_ops** (list[dict]) - 在目标算子后新插入的算子信息。list中每个dict元素的配置方法如下：
            - **name** (str) - 插入的新算子类型。

              - **input_x** (str) - 算子输入input_x的名称。
              - **input_y** (str) - 算子输入input_y的名称。
              - **transpose_a** (bool) - 是否需要对input_x进行转置。
              - **transpose_b** (bool) - 是否需要对input_y进行转置。

        - **data_parallel_num** (int) - 模型训练的数据并行度。
    
    返回：
        混淆后模型(nn.Cell)。

    异常：
        - **TypeError** - `network` 不是nn.Cell类型。
        - **TypeError** - `obf_ratios` 不是Tensor类型。
        - **TypeError** - `obf_config` 不是dict类型。
        - **ValueError** - `obf_ratios` 为空。
        - **ValueError** - `target_modules` 在网络中不存在。
        - **ValueError** - `obf_config` 存在不合规配置项。