mindspore.hal.memory_stats
=============================

.. py:function:: mindspore.hal.memory_stats(device_target)

    返回从内存池查询到的状态信息。

    .. note::
        - 若用户不指定 `device_target` ，将此参数设置为当前已经设置的后端类型。

    参数：
        - **device_target** (str) - 用户指定的后端类型，必须是 ``"CPU"`` ， ``"GPU"`` 以及 ``"Ascend"`` 的其中一个。

    返回：
        dict，查询到的内存信息。

          .. code-block::

            {
                total_reserved_memory(int),
                total_allocated_memory(int),
                total_idle_memory(int),
                total_eager_free_memory(int),
                max_reserved_memory(int),
                max_allocated_memory(int),
                common_mem_pool_stats(dict) {
                    block_unit_size(int),
                    block_counts(int),
                    blocks_info(dict) {
                        block_base_address(str) {
                            block_stream_id(int),
                            block_memory_size(int)
                        }
                    }
                },
                persistent_mem_pool_stats(dict) {
                    block_unit_size(int),
                    block_counts(int),
                    blocks_info(dict) {
                        block_base_address(str) {
                            block_stream_id(int),
                            block_memory_size(int)
                        }
                    }
                }
            }
