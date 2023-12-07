mindspore.ops.LayerNorm
=======================

.. py:class:: mindspore.ops.LayerNorm(begin_norm_axis=1, begin_params_axis=1, epsilon=1e-7)

    .. code-block::
        
        prim = ops.LayerNorm(begin_norm_axis, begin_params_axis, epsilon)
        out = prim(input_x, gamma, beta)
        
    等价于

    .. code-block::

        ops.layer_norm(input_x, gamma, beta, begin_norm_axis, begin_params_axis, epsilon)
        
    更多详情请查看： :func:`mindspore.ops.layer_norm` 。
