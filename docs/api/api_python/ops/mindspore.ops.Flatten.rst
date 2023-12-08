mindspore.ops.Flatten
=====================

.. py:class:: mindspore.ops.Flatten

    .. code-block::
        
        prim = ops.Flatten()
        out = prim(input_x)
        
    等价于

    .. code-block::

        ops.flatten_(input_x)
        
    更多详情请查看： :func:`mindspore.ops.flatten_` 。
