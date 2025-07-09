mindspore.mint.diff
=====================

.. py:function:: mindspore.mint.diff(input, n=1, dim=-1, prepend=None, append=None)

    按指定维度计算输入tensor的n阶前向差分。

    一阶差分的计算公式为：:math:`out[i] = input[i + 1] - input[i]`。
    高阶差分通过递归调用 :func:`mindspore.mint.diff` 实现。

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **input** (Tensor) - 用于计算正向差的张量。
        - **n** (int，可选) - 递归计算正向差的次数。默认值为 ``1``。
        - **dim** (int，可选) - 指定用于计算正相差的维度，默认为最后一个维度。默认值为 ``-1``。
        - **prepend** (Tensor，可选) - 在计算正向差前，在 `input` 的 `dim` 维度上添加相应的值。 `prepend` 的维度需要与 `input` 保持一致，并且除了指定 `dim`，其余维度上， `prepend` 的大小需要与 `input` 保持一致。默认值为 ``None``。
        - **append** (Tensor，可选) - 在计算正向差前，在 `input` 的 `dim` 维度上追加相应的值。 `append` 的维度需要与 `input` 保持一致，并且除了指定 `dim`，其余维度上， `append` 的大小需要与 `input` 保持一致。默认值为 ``None``。

    返回：
        - Tensor