mindspore.obfuscate_ckpt
=========================

.. py:function:: obfuscate_ckpt(network, ckpt_files, target_modules, obf_config=None, saved_path='./', obfuscate_scale=100)

    根据用户配置的混淆策略，对模型的CKPT进行混淆保护，防止攻击者窃取模型资产。

    参数：
        - **network** (nn.Cell) - 待混淆模型。
        - **ckpt_files** (str) - 待混淆的明文权重文件的文件夹路径。
        - **target_modules** (list[str]) - 待混淆算子路径(将在2025/08/30后废弃)。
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

        - **saved_path** (str) - 混淆权重文件的保存路径。
        - **obfuscate_scale** (str) - 权重混淆尺度，控制混淆系数的取值范围(>1的int/float)。
    
    返回：
        解混淆元数据(dict)。

    异常：
        - **TypeError** - `network` 不是nn.Cell类型。
        - **ValueError** - `obf_config` 存在不合法的配置项。
        - **ValueError** - `obfuscate_scale` 不是>1的整数或浮点数。


