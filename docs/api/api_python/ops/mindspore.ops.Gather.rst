mindspore.ops.Gather
====================

.. py:class:: mindspore.ops.Gather(batch_dims=0)

    .. code-block::
        
        prim = ops.Gather(batch_dims)
        out = prim(input_params, input_indices, axis)
        
    等价于

    .. code-block::

        ops.gather(input_params, input_indices, axis, batch_dims)
        
    更多详情请查看： :func:`mindspore.ops.gather` 。
