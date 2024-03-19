mindspore.Layout
================

.. py:class:: mindspore.Layout(device_matrix, alias_name)

    Layout描述了详细的切分信息。

    .. note::
        - 仅在半自动并行或自动并行模式下有效。
        - device_matrix的累乘结果必须等于一个pipeline stage中的设备数。
        - 当layout来构建切分策略时，每个别名只允许用于一次张量的切分。。

    参数：
        - **device_matrix** (tuple) - 描述设备排列的形状，其元素类型为int。
        - **alias_name** (tuple) - device_matrix的每个轴的别名，其元素类型为字符串。

    异常：
        - **TypeError** - Device_matrix不是元组类型。
        - **TypeError** - Alias_name不是元组类型。
        - **ValueError** - Device_matrix长度不等于alias_name长度。
        - **TypeError** - Device_matrix的元素不是int类型。
        - **TypeError** - Alias_name的元素不是str类型。
        - **ValueError** - Alias_name的元素是一个空的str。
        - **ValueError** - Alias_name的元素为“None”。
        - **ValueError** - Alias_name包含重复的元素。

    .. py:method:: to_dict

        将Layout转换为词典 。
