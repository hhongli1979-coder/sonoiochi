mindspore.ops.BiasAdd
=====================

.. py:class:: mindspore.ops.BiasAdd(data_format="NCHW")

    .. code-block::
        
        prim = ops.BiasAdd(data_format)
        out = prim(input_x, bias)
        
    等价于

    .. code-block::

        ops.bias_add(input_x, bias, data_format)
        
    更多详情请查看： :func:`mindspore.ops.bias_add` 。
