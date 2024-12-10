mindspore.set_device
=====================

.. py:function:: mindspore.set_device(device_target, device_id=0)

    设置运行环境的设备目标和设备ID。

    .. note::
        - `device_target` 参数一定要显式设置, 不提供默认值。
    
    参数：
        - **device_target** (str) 必须是 ``"CPU"`` 、 ``"GPU"`` 以及 ``"Ascend"`` 的其中一个。
        - **device_id** (int) - 目标设备的 ID，值必须在 [0， device_num_per_host-1] 中，默认值： ''0'' 。

    返回：
        无返回值。
