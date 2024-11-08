mindspore.ops.multi_scale_deformable_attn_function
========================================================

.. py:class:: mindspore.ops.multi_scale_deformable_attn_function(value, shape, offset, locations, weight)

    多尺度可变形注意力机制，将多个视角的特征图进行融合。

    .. warning::
        这是一个实验性API，后续可能修改或删除

    .. note::
        Atlas训练系列产品不支持。

    参数：
        - **value** (Tensor) - 特征张量，数据类型为 ``'float32, float16'``。 ``'shape'`` 为 :math:`(bs, num_keys, num_heads, embed_dims)`。其中 ``'bs'``为 ``'batch size'``， ``'num_keys'`` 为特征图的大小， ``'num_heads'`` 为头的数量， ``'embed_dims'`` 为特征图的维度，其中 ``'embed_dims'`` 需要为 ``8``的倍数。
        - **shape** (Tensor) - 特征图的形状，数据类型为 ``'int32, int64'``。 ``'shape'`` 为 :math:`(num_levels, 2)`。其中 ``'num_levels'``为特征图的数量， ``2``分别代表 ``'H, W'``。
        - **offset** (Tensor) - 偏移量张量，数据类型为 ``'int32, int64'``。 ``'shape'`` 为 :math:`(num_levels)`
        - **locations** (Tensor) - 位置张量，数据类型为 ``'float32, float16'``。 ``'shape'`` 为 :math:`(bs, num_queries, num_heads, num_levels, num_points, 2)`。其中 ``'bs'``为 ``'batch size'``， ``'num_queries'``为查询的数量， ``'num_heads'``为头的数量， ``'num_levels'``为特征图的数量， ``'num_points'``为采样点的数量， ``2``分别代表 ``'y, x'``。
        - **weight** (Tensor) - 权重张量，数据类型为 ``'float32, float16'``。 ``'shape'`` 为 :math:`(bs, num_queries, num_heads, num_levels, num_points)`。其中 ``'bs'``为 ``'batch size'``， ``'num_queries'``为查询的数量， ``'num_heads'``为头的数量， ``'num_levels'``为特征图的数量， ``'num_points'``为采样点的数量。

    返回：
        Tensor，融合后的特征张量，数据类型为 ``'float32, float16'``。 ``'shape'`` 为 :math:`(bs, num_queries, num_heads*embed_dims)`。

    异常：
        - **RuntimeError** - `value` 的数据类型不为 ``'float32, float16'``。
        - **RuntimeError** - `shape` 的数据类型不为 ``'int32, int64'``。
        - **RuntimeError** - `offset` 的数据类型不为 ``'int32, int6'``。
        - **RuntimeError** - `locations` 的数据类型不为 ``'float32, float16'``。
        - **RuntimeError** - `weight` 的数据类型不为 ``'float32, float16'``。
        - **RuntimeError** - `embed_dims` 不为 ``8``。