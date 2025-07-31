mindspore.common.np_dtype
===========================

.. class:: mindspore.common.np_dtype

    Numpy data type for MindSpore.

    The actual path of ``np_dtype`` is ``/mindspore/common/np_dtype.py``.
    Run the following command to import the package:

    .. code-block::

        from mindspore.common import np_dtype

    .. note::

        The types in the ``np_dtype`` module are only designed for constructing tensors corresponding to specific NumPy types. They do not provide the complete computational capabilities available in NumPy. These types are effective only when the runtime version of Numpy is not less than the version of Numpy at the time of compilation, and the major versions are same.

    * **Numeric Type**

      ============================   =================
      Type                            Description
      ============================   =================
      ``bfloat16``                   The ``bfloat16`` data type under NumPy.
      ``float8_e5m2``                The ``float8_e5m2`` data type under NumPy.
      ``float8_e4m3fn``              The ``float8_e4m3fn`` data type under NumPy.
      ``hifloat8``                   The ``hifloat8`` data type under NumPy.
      ============================   =================
