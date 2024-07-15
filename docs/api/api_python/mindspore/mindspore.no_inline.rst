mindspore.no_inline
===================

.. py:function:: mindspore.no_inline(fn=None)

<<<<<<< HEAD
    指定python 函数是可复用的。该函数在前端编译为可复用的子图，该子图不inline到大图中。

    参数:
        - **fn** (function): - python 函数。如果是cell的方法，请参考 :func:`mindspore.lazy_inline`。
=======
    指定python 函数是可复用的。该函数在前端编译为可复用的子图，该子图不inline。

    参数：
        - **fn** (function) - python 函数。如果是cell的方法，请参考 :func:`mindspore.lazy_inline`。
>>>>>>> upstream/br_base

    返回：
        function，原始函数。
