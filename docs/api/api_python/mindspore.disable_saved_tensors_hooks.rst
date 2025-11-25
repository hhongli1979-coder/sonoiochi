mindspore.disable_saved_tensors_hooks
=====================================

.. py::function:: mindspore.disable_saved_tensors_hooks(func)

    一个静态图模式下的装饰器，用于取消通过 :func:`mindspore.register_saved_tensors_hooks` 注册的 
    ``pack_hook`` 和 ``unpack_hook`` 函数。

    参数:
        - **func** (Function) - 通过函数 :func:`mindspore.register_saved_tensors_hooks` 注册saved tensors hooks后需要被
            取消hooks的对象。

    .. note::
        该装饰器只支持图模式。
