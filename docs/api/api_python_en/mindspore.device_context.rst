mindspore.device_context
===========================

The device_context encapsulates the interface for querying the number of devices with whether the currently specified backend is available.

Cpu Device Backend Management
-----------------------------

.. autosummary::
    :toctree: device_context
    :nosignatures:
    :template: classtemplate.rst

    mindspore.device_context.cpu.device_count
    mindspore.device_context.cpu.is_available

Gpu Device Backend Management
------------------------------
    mindspore.device_context.gpu.device_count
    mindspore.device_context.gpu.is_available
    mindspore.device_context.gpu.op_precision.conv_allow_tf32
    mindspore.device_context.gpu.op_precision.conv_dgrad_algo
    mindspore.device_context.gpu.op_precision.conv_fprop_algo
    mindspore.device_context.gpu.op_precision.conv_wgrad_algo
    mindspore.device_context.gpu.op_precision.matmul_allow_tf32

Ascend Device Backend Management
---------------------------------