mindspore.ops.FFTWithSize
=========================

.. py:class:: mindspore.ops.FFTWithSize(signal_ndim, inverse, real, norm='backward', onesided=True, signal_sizes=())

    .. code-block::
        
        prim = ops.FFTWithSize(signal_ndim, inverse, real, norm, onesided, signal_sizes)
        out = prim(x)
        
    等价于

    .. code-block::

        ops.fft_with_size_(x, signal_ndim, inverse, real, norm, onesided, signal_sizes)
        
    更多详情请查看： :func:`mindspore.ops.fft_with_size_` 。
