mindspore.ops.ExpandDims
========================

.. py:class:: mindspore.ops.ExpandDims

    .. code-block::
        
        prim = ops.ExpandDims()
        out = prim(x, axis)
        
    等价于

    .. code-block::

        ops.expand_dims(x, axis)
        
    更多详情请查看： :func:`mindspore.ops.expand_dims` 。
