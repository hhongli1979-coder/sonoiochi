mindspore.ops.Argmin
====================

.. py:class:: mindspore.ops.Argmin(axis=-1, output_type=mstype.int32)

    .. code-block::
        
        prim = ops.Argmin(axis, output_type)
        out = prim(x)
        
    等价于

    .. code-block::

        ops.argmin_(x, axis, output_type)
        
    更多详情请查看： :func:`mindspore.ops.argmin_` 。
