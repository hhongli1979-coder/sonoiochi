mindspore.ops.NanToNum
======================

.. py:class:: mindspore.ops.NanToNum(nan=0.0, posinf=65504.0, neginf=-65504.0)

    .. code-block::
        
        prim = ops.NanToNum(nan, posinf, neginf)
        out = prim(input)
        
    等价于

    .. code-block::

        ops.nan_to_num_(input, nan, posinf, neginf)
        
    更多详情请查看： :func:`mindspore.ops.nan_to_num_` 。
