mindspore.nn.Unfold
====================

.. py:class:: mindspore.nn.Unfold(ksizes, strides, rates, padding='valid')

    从图像特征中提取滑窗的区域块。

    输入格式为 ``NCHW``，其中
    - :math:`N` 为 batch size
    - :math:`C` 为通道数
    - :math:`H` 为特征高度
    - :math:`W` 为特征宽度


    参数：
        - **ksizes** (Union[tuple[int], list[int]]) - 滑窗大小。
        - **strides** (Union[tuple[int], list[int]]) - 滑窗步长。
        - **rates** (Union[tuple[int], list[int]]) - 滑窗元素之间的空洞个数。
        - **padding** (str) - 填充模式，可选值为 ``"same"`` 或 ``"valid"``。默认值： ``"valid"`` 。

          - ``"same"`` - 所取区域块的部可超出原始特征图，超出的部分填充为0。
          - ``"valid"`` - 所取的区域块必须在原始特征图以内。

        `ksizes` `strides` 与 `rates` 的输入格式均为 [1, row, col, 1]， 4个 int 组成的 tuple 或 list。

    输入：
        Tensor，shape为 :math:`[in\_batch, in\_depth, in\_row, in\_col]`。

    输出：
        Tensor，shape为 :math:`(out\_batch, out\_depth, out\_row, out\_col)`，且 `out_batch` 与 `in_batch` 相同。

        - :math:`out\_depth = ksize\_row * ksize\_col * in\_depth`
        - :math:`out\_row = (in\_row - (ksize\_row + (ksize\_row - 1) * (rate\_row - 1))) // stride\_row + 1`
        - :math:`out\_col = (in\_col - (ksize\_col + (ksize\_col - 1) * (rate\_col - 1))) // stride\_col + 1`
