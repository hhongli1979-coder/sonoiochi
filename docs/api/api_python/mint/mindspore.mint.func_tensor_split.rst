mindspore.mint.tensor_split
============================

.. py:function:: mindspore.mint.tensor_split(input, indices_or_sections, dim=0)

    将输入张量沿指定维度 `dim` 按照 `indices_or_sections` 指定的切分索引或段数拆分为多个子张量。

    参数：
        - **input** (Tensor) - 待分割的Tensor。
        - **indices_or_sections** (Union[int, tuple(int), list(int)]) - 

          - 如果 `indices_or_sections` 是整数类型n，输入tensor将分割成n份。

            - 如果 :math:`input.shape[dim]` 能被n整除，那么子切片的大小相同，为 :math:`input.shape[dim] / n` 。
            - 如果 :math:`input.shape[dim]` 不能被n整除，那么前 :math:`input.shape[dim] \bmod n` 个切片的大小为 :math:`input.shape[dim] // n + 1` ，其余切片的大小为 :math:`input.shape[dim] // n` 。

          - 如果 `indices_or_sections` 类型为tuple(int) 或 list(int)，那么输入tensor将在tuple或list中的索引处切分。例如：给定参数 :math:`indices\_or\_sections=[1, 4]` 和 :math:`dim=0` 将得到切片 :math:`input[:1]` ， :math:`input[1:4]` ，和 :math:`input[4:]` 。
          - 如果 `indices_or_sections` 为Tensor，必须是CPU上的零维或一维长整型张量。
        - **dim** (int，可选) - 指定分割轴。默认值： ``0`` 。

    返回：
        tuple[Tensor]。
