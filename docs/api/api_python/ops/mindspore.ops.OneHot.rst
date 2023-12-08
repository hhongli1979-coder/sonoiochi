mindspore.ops.OneHot
====================

.. py:class:: mindspore.ops.OneHot(axis=-1)

    .. code-block::
        
        prim = ops.OneHot(axis)
        out = prim(indices, depth, on_value, off_value)
        
    等价于

    .. code-block::

        ops.one_hot_(indices, depth, on_value, off_value, axis)
        
    更多详情请查看： :func:`mindspore.ops.one_hot_` 。
