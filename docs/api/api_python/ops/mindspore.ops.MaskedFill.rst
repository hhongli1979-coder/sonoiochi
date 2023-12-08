mindspore.ops.MaskedFill
========================

.. py:class:: mindspore.ops.MaskedFill

    .. code-block::
        
        prim = ops.MaskedFill()
        out = prim(input, mask, value)
        
    等价于

    .. code-block::

        ops.masked_fill(input, mask, value)
        
    更多详情请查看： :func:`mindspore.ops.masked_fill` 。
