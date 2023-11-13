mindspore.ops.histogramdd
=========================

.. py:function:: mindspore.ops.histogramdd(input, bins, *, range=None, weight=None, density=False)

    计算Tensor中数值的多维直方图。

    将最内层维度大小为N的输入Tensor的元素解释为N维点的集合。将每个点映射到一组N维直方中，并返回每个直方中的数量（或总权重）。

    `input` 必须是至少具有二维的Tensor。如果输入的shape为 :math:`(M, N)` ，则其M行中的每一行都定义N维空间中的一个点。如果输入具有三个或更多维度，则除最后一个维度之外的所有维度都会被展平。

    每个维度都与其自身严格递增的直方图边缘序列独立关联。可以通过给 `bins` 传递一维Tensor序列来显式指定每个直方的边缘，也可以传入整数来指定每个维度中等宽的序列来自动构造直方图边缘。

    参数：
        - **input** (Tensor) - 输入的Tensor。
        - **bins** (Union[int, tuple, list, Tensor]) - 用于指定直方图边缘。`bins` 可以是N个一维Tensor的序列、N 个整数的序列或单个整数。

          - 如果 `bins` 是N个 1D 张量的序列，则它显式指定直方边缘的N个序列。每个一维张量应包含一个严格递增的序列，其中至少有一个元素。 K个直方边缘的序列定义了K-1个直方，明确指定了所有直方的左边缘和右边缘。
          - 如果 `bins` 是N个整数的序列，则它指定每个维度中等宽直方的数量。默认情况下，每个维度中最左边和最右边的直方边缘由相应维度中输入张量的最小和最大元素确定。也可以提供 `range` 参数来手动指定每个维度中最左边和最右边的直方边缘。
          - 如果 `bins` 是int，则它指定所有维度的等宽直方的数量。

    关键字参数：
        - **range** (Union[list, tuple], 可选) - 指定了每个维度上直方中左边缘和右边缘的范围。默认值： ``None``。
        - **weight** (Tensor, 可选) - 默认情况下，输入中每个值的权重为1。如需指定，需传入形状为 `(N,)` 的权重Tensor，其值`w_i`分别加权输入Tensor中的`(x_i, y_i, z_i, …)`。默认值： ``None``。
        - **density** (bool, 可选) - 如果为 ``False``（默认值），则返回每个 `bin` 中的样本数。如果为 ``True``，则返回概率密度。默认值： ``False``。

    返回：
        (Tensor, list of Tensor)，直方图和条柱边的值。

    异常：
        - **TypeError** - `input` 不是Tensor。
        - **ValueError** - `bins` 不是2维Tensor。
        - **ValueError** - `如果 `bins` 不是int或Tensor的序列，也不是int类型。
        - **TypeError** - `range` 的长度和输入Tensor的维度不匹配。