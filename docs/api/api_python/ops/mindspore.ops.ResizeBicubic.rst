mindspore.ops.ResizeBicubic
===========================

.. py:class:: mindspore.ops.ResizeBicubic(align_corners=False, half_pixel_centers=False)

    .. code-block::
        
        prim = ops.ResizeBicubic(align_corners, half_pixel_centers)
        out = prim(image, size)
        
    等价于

    .. code-block::

        ops.resize_bicubic(image, size, align_corners, half_pixel_centers)
        
    更多详情请查看： :func:`mindspore.ops.resize_bicubic` 。
