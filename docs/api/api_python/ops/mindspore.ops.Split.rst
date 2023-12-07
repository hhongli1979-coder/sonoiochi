mindspore.ops.Split
===================

.. py:class:: mindspore.ops.Split(axis=0, output_num=1)

    .. code-block::
        
        prim = ops.Split(axis, output_num)
        out = prim(input_x)
        
    等价于

    .. code-block::

        ops.split_(input_x, axis, output_num)
        
    更多详情请查看： :func:`mindspore.ops.split_` 。
