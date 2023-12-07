mindspore.ops.AvgPool
=====================

.. py:class:: mindspore.ops.AvgPool(kernel_size=1, strides=1, pad_mode='VALID', data_format='NCHW')

    .. code-block::
        
        prim = ops.AvgPool(kernel_size, strides, pad_mode, data_format)
        out = prim(x)
        
    等价于

    .. code-block::

        ops.avg_pool(x, kernel_size, strides, pad_mode, data_format)
        
    更多详情请查看： :func:`mindspore.ops.avg_pool` 。
