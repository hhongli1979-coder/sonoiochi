mindspore.mint.addmv
====================

.. py:function:: mindspore.mint.addmv(input, mat, vec, *, beta=1, alpha=1)

    将矩阵 `mat` 和向量 `vec` 相乘，结果与输入 `input` 相加。

    .. math::
        output = \beta input + \alpha (mat @ vec)

    .. note::
        - 如果 `mat` 是一个大小为 :math:`(N, M)` 的tensor，且 `vec` 是一个大小为 :math:`M` 的一维tensor，那么 `input` 必须是可广播的，并且是一个大小为 :math:`N` 的一维tensor。
        - 若 `beta` 为0，那么 `input` 将被忽略。

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **input** (Tensor) - 输入tensor。
        - **mat** (Tensor) - 被乘的矩阵tensor。
        - **vec** (Tensor) - 被乘的向量tensor。

    关键字参数：
        - **beta** (Union[float, int], 可选) - `input` 的尺度因子，默认 ``1``。
        - **alpha** (Union[float, int]，可选) - （ `mat` @ `vec` ）的尺度因子，默认 ``1``。

    返回：
        Tensor
