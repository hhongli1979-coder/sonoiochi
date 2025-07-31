mindspore.common.np_dtype
=========================

.. py:class:: mindspore.common.np_dtype

    MindSpore的Numpy数据类型。

    `np_dtype` 的实际路径为 `/mindspore/common/np_dtype.py` 。运行以下命令导入环境：

    .. code-block::

        from mindspore.common import np_dtype

    .. note::

        ``np_dtype`` 模块中的Numpy类型仅用于构造对应类型的Tensor，它们不保证提供 NumPy 下的完整计算能力。这些类型仅在运行时 NumPy 的版本不小于编译时的 NumPy 版本，且主版本号一致时生效。

    - **数值型**

      ==============================================   =============================
      定义                                              描述
      ==============================================   =============================
      ``bfloat16``                                     NumPy下的 ``bfloat16`` 数据类型。
      ``float8_e5m2``                                  NumPy下的 ``float8_e5m2`` 数据类型。
      ``float8_e4m3fn``                                NumPy下的 ``float8_e4m3fn`` 数据类型。
      ``hifloat8``                                     NumPy下的 ``hifloat8`` 数据类型。
      ==============================================   =============================
