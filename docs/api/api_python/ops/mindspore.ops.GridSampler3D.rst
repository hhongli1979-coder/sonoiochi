mindspore.ops.GridSampler3D
===========================

.. py:class:: mindspore.ops.GridSampler3D(interpolation_mode='bilinear', padding_mode='zeros', align_corners=False)

    .. code-block::
        
        prim = ops.GridSampler3D(interpolation_mode, padding_mode, align_corners)
        out = prim(input_x, grid)
        
    等价于

    .. code-block::

        ops.grid_sampler_3d(input_x, grid, interpolation_mode, padding_mode, align_corners)
        
    更多详情请查看： :func:`mindspore.ops.grid_sampler_3d` 。
