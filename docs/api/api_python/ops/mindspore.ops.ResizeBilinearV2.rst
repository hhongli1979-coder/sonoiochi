mindspore.ops.ResizeBilinearV2
==============================

.. py:class:: mindspore.ops.ResizeBilinearV2(align_corners=False, half_pixel_centers=False)

    .. code-block::
        
        prim = ops.ResizeBilinearV2(align_corners, half_pixel_centers)
        out = prim(image, size)
        
    等价于

    .. code-block::

        ops.resize_bilinear(image, size, align_corners, half_pixel_centers)
        
    更多详情请查看： :func:`mindspore.ops.resize_bilinear` 。
