mindspore.ops.Argmax
====================

.. py:class:: mindspore.ops.Argmax(axis=-1, output_type=mstype.int32)

    .. code-block::
        
        prim = ops.Argmax(axis, output_type)
        out = prim(x)
        
    等价于

    .. code-block::

        ops.argmax_(x, axis, output_type)
        
    更多详情请查看： :func:`mindspore.ops.argmax_` 。
