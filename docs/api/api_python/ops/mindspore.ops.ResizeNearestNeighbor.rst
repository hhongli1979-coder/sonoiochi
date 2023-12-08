mindspore.ops.ResizeNearestNeighbor
===================================

.. py:class:: mindspore.ops.ResizeNearestNeighbor(size, align_corners=False, half_pixel_centers=False)

    .. code-block::
        
        prim = ops.ResizeNearestNeighbor(size, align_corners, half_pixel_centers)
        out = prim(image_in)
        
    等价于

    .. code-block::

        ops.resize_nearest_neighbor(image_in, size, align_corners, half_pixel_centers)
        
    更多详情请查看： :func:`mindspore.ops.resize_nearest_neighbor` 。
