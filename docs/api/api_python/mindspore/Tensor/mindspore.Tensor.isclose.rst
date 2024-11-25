mindspore.Tensor.isclose
========================

.. py:method:: Tensor.isclose(other, rtol=1e-05, atol=1e-08, equal_nan=False)

    返回一个布尔型Tensor，表示 `input` 的每个元素与 `other` 的对应元素在给定容忍度内是否“接近”。其中“接近”的数学公式为：

    .. math::

        |input-other| <= atol + rtol * |other|

    参数：
        - **rtol** (float，可选) - 相对容忍度值，默认： ``1e-05`` 。
        - **atol** (float，可选) - 绝对容忍度值，默认： ``1e-08`` 。
        - **equal_nan** (bool，可选) - 如果设置为 ``True`` ，可以认为两个 ``NaN`` 是相等的，默认值： ``False`` 。

    输入：
        - **input** (Tensor) - 对比的第一个输入。
        - **other** (Tensor) - 对比的第二个输入。

    输出：
        Tensor。shape与广播后的shape相同，数据类型是Bool。
