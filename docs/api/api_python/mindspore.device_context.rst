mindspore.device_context
===========================

device_context中封装了设备数量查询与当前指定后端是否可用的接口。

CPU设备后端管理
-------------------------

.. mscnautosummary::
    :toctree: device_context
    :nosignatures:
    :template: classtemplate.rst

    mindspore.device_context.cpu.device_count
    mindspore.device_context.cpu.is_available

GPU设备后端管理
-------------------------
    mindspore.device_context.gpu.device_count
    mindspore.device_context.gpu.is_available
    mindspore.device_context.gpu.op_precision.conv_allow_tf32
    mindspore.device_context.gpu.op_precision.conv_dgrad_algo
    mindspore.device_context.gpu.op_precision.conv_fprop_algo
    mindspore.device_context.gpu.op_precision.conv_wgrad_algo
    mindspore.device_context.gpu.op_precision.matmul_allow_tf32

Ascend设备后端管理
-------------------------
