mindspore.mindspore_summary.netsummary
==================

.. py:method:: summary(net, input_size, batch_size=-1, device_target="GPU", device_id=0, dtypes=None)

    打印net的网络结构、参数规模和内存占用信息。

    参数：
        - **net** (Cell) - 网络结构。
        - **input_size** (Union[int, tuple]) - 网络输入的shape。
        - **batch_size** (int) - 输入数据的batch_size，默认为-1。
        - **device_target** (str) - 运行设备类型，默认为GPU。
        - **device_id** (int) - 运行设备id，默认为0。
        - **dtypes** (Union[str, tuple]) - 输入数据的类型，默认为None。
    
    输出：
        - **params_info** (dict) - 网络参数信息。

.. py:method:: summary_string(net, input_size, batch_size=-1, device_target="GPU", device_id=0, dtypes=None)

    获取net的网络结构、参数规模和内存占用信息。

    参数：
        - **net** (Cell) - 网络结构。
        - **input_size** (Union[int, tuple]) - 网络输入的shape。
        - **batch_size** (int) - 输入数据的batch_size，默认为-1。
        - **device_target** (str) - 运行设备类型，默认为GPU。
        - **device_id** (int) - 运行设备id，默认为0。
        - **dtypes** (Union[str, tuple]) - 输入数据的类型，默认为None。
    
    输出：
        - **summary_str** (str) - 网络结构、参数规模和内存占用信息。
        - **total_params** (int) - 参数总数。
        - **trainable_params** (int) - 可训练参数总数。