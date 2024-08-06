mindspore.ops.min_ex
==============================
min_ex(input)
---------------------------
    
    仅有一个张量作为输入的情况，将张量展开为一维，返回最小值。

    参数：
        - **input** (Tensor) - 输入任意维度的Tensor。

    返回：
        - **output_x** (Tensor) - 输入Tensor的最小元素值。
    异常：
        - **TypeError** - `input` 不是Tensor。


min_ex(input, dim=None, keepdims=False)
-------------------------------------------------------

    在给定轴上计算输入Tensor的最小值。并且返回最小值和索引。

    .. warning::
        - 如果有多个最小值，则取第一个最小值的索引。

    参数
        - **input** (Tensor) - 输入任意维度的Tensor。
        - **dim** (int) - 指定计算维度。默认值： ``None`` 。
        - **keepdims** (bool) - 表示是否减少维度，如果为 ``True`` ，输出将与输入保持相同的维度；如果为 ``False`` ，输出将减少维度。默认值： ``False`` 。

    返回：
        tuple (Tensor)，表示2个Tensor组成的tuple，包含对应的索引和输入Tensor的最小值。

        - **output_x** (Tensor) - 输入Tensor的最小值，其shape与 `index` 相同，数据类型与 `input` 相同。
        - **index** (Tensor) - 输入Tensor最小值的索引，其数据类型为int64。如果 `keepdims` 为 ``True`` ，则输出Tensor的shape为 :math:`(input_1, input_2, ..., input_{axis-1}, 1, input_{axis+1}, ..., input_N)` 。否则，shape为 :math:`(input_1, input_2, ..., input_{axis-1}, input_{axis+1}, ..., input_N)` 。

    异常：
        - **TypeError** - `input` 不是Tensor。
        - **TypeError** - `dim` 不是int。

min_ex(input, other)
---------------------
    
    输入两个尺寸相同的张量，对应位置，返回较小的元素作为值，尺寸与输入相同。

    参数：
        - **input** (Tensor) - 输入任意维度的Tensor。
        - **other** (Tensor) - 输入与x的维度相同的Tensor。

    返回：
        - **output_x** (Tensor) - x和y对比后，较小的对应位置的元素值。
