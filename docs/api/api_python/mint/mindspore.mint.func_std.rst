mindspore.mint.std
==================

.. py:function:: mindspore.mint.std(dim=None, correction=1, keepdim=False)

    返回输入Tensor在 `dim` 对应维度上的标准差。

    .. math::
        out=\sqrt{\frac{1}{N-\delta N}\sum_{j-1}^{N-1}\left(s e l f_{i j}-\overline{x_{i}}\right)^{2}}

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **dim** (Union[int, tuple(int), list(int), Tensor]，可选) - 要进行规约计算的维度。只允许常量值。假设 `input_x` 的秩为 `r` ，取值范围 :math:`[-r,r)` 。默认值:  ``None`` ，对所有维度进行规约。
        - **correction** (int, 可选) - 是否应用贝塞尔校正。如果为 ``1`` ，则使用贝塞尔校正进行无偏估计。如果为 ``0`` ，则通过有偏估计计算标准差。默认值： ``1`` 。
        - **keepdim** (bool，可选) - 是否保持输入与输出Tensor维度一致。如果为 ``True`` ，保留 `dim` 指定的维度，但其尺寸变为1。如果为 ``False`` ，不保留这些维度。默认值： ``False`` 。

    输入：
        - **input** (Tensor[Number]) - 输入Tensor。shape为 :math:`(N, *)` ，其中 :math:`*` 为任意数量的额外维度。支持的数据类型：float16、float32。

    输出：
        Tensor (output_std)，标准差。

    异常：
        - **TypeError** - 如果 `keepdim` 不是bool。
        - **TypeError** - 如果 `input_x` 不是Tensor。
        - **ValueError** - 如果 `dim` 不是int、tuple、list或Tensor。
