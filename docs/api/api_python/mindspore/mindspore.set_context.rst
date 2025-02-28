mindspore.set_context
======================

.. py:function:: mindspore.set_context(**kwargs)

    设置运行环境的context。

    在运行程序之前，应配置context。如果没有配置，默认情况下将根据设备目标进行自动设置。

    .. note::
        设置属性时，必须输入属性名称。net初始化后不建议更改模式，因为一些操作的实现在Graph模式和PyNative模式下是不同的。默认值： ``PYNATIVE_MODE`` 。

    某些配置适用于特定的设备，某些参数将会在未来版本中废弃并移除（在第二列中用D标记），建议使用第四列的方法代替。
    有关详细信息，请参见下表：

    +-------------------------+------------------------------+----------------------------------------+----------------------------+
    | 功能分类                |    配置参数                  |    新API                               |          硬件平台支持      |
    +=========================+==============================+========================================+============================+
    | 系统配置                |   device_id                  |  :func:`~.set_device`                  |   CPU/GPU/Ascend           |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |   device_target              |  :func:`~.set_device`                  |   CPU/GPU/Ascend           |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  max_device_memory           |  :func:`~.set_memory`                  |  GPU/Ascend                |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  variable_memory_max_size    |  :func:`~.set_memory`                  |  Ascend                    |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  mempool_block_size          |  :func:`~.set_memory`                  |  GPU/Ascend                |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  op_timeout                  |  :func:`~.execute_timeout`             |  Ascend                    |
    +-------------------------+------------------------------+----------------------------------------+----------------------------+
    | 调试配置                |  save_graphs                 |  MS_DEV_SAVE_GRAPHS                    |  CPU/GPU/Ascend            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  save_graphs_path            |  MS_DEV_SAVE_GRAPHS_PATH               |  CPU/GPU/Ascend            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  deterministic               |  :func:`~.set_deterministic`           |  Ascend                    |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  print_file_path             |  NA                                    |  Ascend                    |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  env_config_path             |  NA                                    |  CPU/GPU/Ascend            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  precompile_only             |  MS_DEV_PRECOMPILE_ONLY                |  CPU/GPU/Ascend            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  reserve_class_name_in_scope |  NA                                    |  CPU/GPU/Ascend            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  pynative_synchronize        |  :func:`~.launch_blocking`             |  CPU/GPU/Ascend            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  debug_level                 |  NA                                    |  CPU/GPU/Ascend            |
    +-------------------------+------------------------------+----------------------------------------+----------------------------+
    | 执行控制                |   mode                       |  NA                                    |   CPU/GPU/Ascend           |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  enable_reduce_precision     |  NA                                    |  Ascend                    |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  aoe_tune_mode               |  :func:`~.aoe_tune_mode`               |  Ascend                    |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  aoe_config                  |  :func:`~.aoe_job_type`                |  Ascend                    |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  check_bprop                 |  NA                                    |  CPU/GPU/Ascend            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  max_call_depth              |  :func:`~.set_recursion_limit`         |  CPU/GPU/Ascend            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  grad_for_scalar             |  derivative                            |  CPU/GPU/Ascend            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  enable_compile_cache        |  MS_COMPILER_CACHE_ENABLE              |  CPU/GPU/Ascend            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  inter_op_parallel_num       |  :func:`~.dispatch_threads_num`        |  CPU/GPU/Ascend            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  runtime_num_threads         |  :func:`~.threads_num`                 |  CPU/GPU/Ascend            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  compile_cache_path          |  NA                                    |  CPU/GPU/Ascend            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  disable_format_transform    |  NA                                    |  GPU                       |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  support_binary              |  NA                                    |  CPU/GPU/Ascend            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  memory_optimize_level       |  :func:`~.set_memory`                  |  CPU/GPU/Ascend            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  memory_offload              |  NA                                    |  GPU/Ascend                |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  ascend_config               |  :func:`~.precision_mode`              |  Ascend                    |
    |                         |                              |                                        |                            |
    |                         |                              |  :func:`~.op_precision_mode`           |                            |
    |                         |                              |                                        |                            |
    |                         |                              |  :func:`~.matmul_allow_hf32`           |                            |
    |                         |                              |                                        |                            |
    |                         |                              |  :func:`~.conv_allow_hf32`             |                            |
    |                         |                              |                                        |                            |
    |                         |                              |  :func:`~.op_compile`                  |                            |
    |                         |                              |                                        |                            |
    |                         |                              |  :func:`~.debug_option`                |                            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  jit_syntax_level            |  NA                                    |  CPU/GPU/Ascend            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  gpu_config                  |  :func:`~.conv_allow_tf32`             |  GPU                       |
    |                         |                              |                                        |                            |
    |                         |                              |  :func:`~.matmul_allow_tf32`           |                            |
    |                         |                              |                                        |                            |
    |                         |                              |  :func:`~.conv_fprop_algo`             |                            |
    |                         |                              |                                        |                            |
    |                         |                              |  :func:`~.conv_wgrad_algo`             |                            |
    |                         |                              |                                        |                            |
    |                         |                              |  :func:`~.conv_dgrad_algo`             |                            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  jit_config                  |  NA                                    |  CPU/GPU/Ascend            |
    |                         +------------------------------+----------------------------------------+----------------------------+
    |                         |  exec_order                  |  NA                                    |  Ascend                    |
    +-------------------------+------------------------------+----------------------------------------+----------------------------+

    参数：
        - **device_id** (int) - 表示目标设备的ID。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.set_device` 代替。
        - **device_target** (str) - 表示程序运行的目标设备，支持 'Ascend'、 'GPU'和 'CPU'。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.set_device` 代替。
        - **max_device_memory** (str) - 设置设备可用的最大内存。格式为"xxGB"。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.runtime.set_memory` 代替。
        - **variable_memory_max_size** (str) - 此参数将在后续版本中废弃，请使用接口 :func:`mindspore.runtime.set_memory` 代替。
        - **mempool_block_size** (str) - 设置设备内存池的块大小。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.runtime.set_memory` 代替。
        - **op_timeout** (int) - 设置一个算子的最大执行时间。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.device_context.ascend.op_debug.execute_timeout` 代替。
        - **save_graphs** (bool 或 int) - 表示是否保存中间编译图。此参数将在后续版本中废弃，请使用环境变量 `MS_DEV_SAVE_GRAPHS` 代替。
        - **save_graphs_path** (str) - 表示保存计算图的路径。默认值： ``"."`` 。如果指定的目录不存在，系统将自动创建该目录。在分布式训练中，图形将被保存到 `save_graphs_path/rank_${rank_id}/` 目录下。 `rank_id` 为集群中当前设备的ID。此参数将在后续版本中废弃，请使用环境变量 `MS_DEV_SAVE_GRAPHS_PATH` 代替。
        - **deterministic** (str) - 算子确定性计算。 ``ON`` 或 ``OFF`` ，默认 ``OFF`` 。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.set_deterministic` 代替。
        - **precompile_only** (bool) - 是否仅预编译网络。默认 ``False`` 。此参数将在后续版本中废弃，请使用环境变量 `MS_DEV_PRECOMPILE_ONLY` 代替。
        - **pynative_synchronize** (bool) - 是否启动设备同步执行。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.runtime.launch_blocking` 代替。
        - **aoe_tune_mode** (str) - AOE调优。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.device_context.ascend.op_tuning.aoe_tune_mode` 代替。
        - **aoe_config** (dict) - aoe专用参数。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.device_context.ascend.op_tuning.aoe_job_type` 代替。
        - **max_call_depth** (int) - 函数调用最大深度。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.set_recursion_limit` 代替。
        - **grad_for_scalar** (bool) - 是否获取标量梯度。默认 ``False`` 。此参数将在后续版本中废弃。
        - **enable_compile_cache** (bool) - 是否加载或者保存图编译缓存。此参数将在后续版本中废弃，请使用环境变量 `MS_COMPILER_CACHE_ENABLE` 代替。
        - **compile_cache_path** (str) - 保存编译缓存的路径。默认 ``"."`` 。此参数将在后续版本中废弃，请使用环境变量 `MS_COMPILER_CACHE_PATH` 代替。
        - **inter_op_parallel_num** (int) - 算子间并行数控制。 默认 ``0`` 。此参数将在后续版本中废弃。请使用接口 :func:`mindspore.runtime.dispatch_threads_num` 代替。
        - **runtime_num_threads** (int) - 运行时actor和CPU算子核使用的线程池线程数，默认 ``30`` 。此参数将在后续版本中废弃。请使用接口 :func:`mindspore.device_context.cpu.op_tuning.threads_num` 代替。
        - **memory_optimize_level** (str) - 内存优化级别，默认 ``O0`` 。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.runtime.set_memory` 代替。
        - **memory_offload** (str) - 是否开启Offload功能，在内存不足场景下将空闲数据临时拷贝至Host侧内存。其值必须在['ON', 'OFF']范围中，默认 ``'OFF'`` 。
        - 
          - ON：开启memory offload功能。在Ascend硬件平台，在图编译等级不为O0时本参数不生效；设置memory_optimize_level='O1'时本参数不生效。
          - OFF：关闭memory offload功能。

          此参数将在后续版本中废弃，请使用 `mindspore.Parameter` 的 `device` 参数代替。

        - **ascend_config** (dict) - 设置Ascend硬件平台参数.

          - **precision_mode** (str): 混合精度模式设置。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.device_context.ascend.op_precision.precision_mode` 代替。
          - **jit_compile** (bool): 是否在线编译。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.device_context.ascend.op_tuning.op_compile` 代替。
          - **matmul_allow_hf32** (bool): 是否为Matmul类算子使能FP32转换为HF32。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.device_context.ascend.op_precision.matmul_allow_hf32` 代替。
          - **conv_allow_hf32** (bool): 是否为Conv类算子使能FP32转换为HF32。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.device_context.ascend.op_precision.conv_allow_hf32` 代替。
          - **op_precision_mode** (str): 算子精度模式配置文件路径。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.device_context.ascend.op_precision.op_precision_mode` 代替。
          - **op_debug_option** (str): Ascend算子调试配置。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.device_context.ascend.op_debug.debug_option` 代替。
          - **ge_options** (dict): 设置CANN的options配置项。此参数将在后续版本中废弃，请使用接口mindspore.jit(backend='GE',options={"ge_options"})代替
          - **atomic_clean_policy** (int): 清理网络中atomic算子占用的内存的策略。默认 ``1`` , 不集中清理。 ``0``表示集中清理。此参数将在后续版本中废弃，请使用接口mindspore.jit(backend='GE',options={"ge_options":{"global":{"ge.exec.atomicCleanPolicy":"0"}}})代替
          - **exception_dump** (str): 开启Ascend算子异常dump。默认值： ``"2"``。此参数将在后续版本中废弃，请使用接口mindspore.jit(backend='GE',options={"ge_options":{"global":{"ge.exec.enable_exception_dump":"2"}}})
          - **parallel_speed_up_json_path** (Union[str, None]): 并行加速配置文件，配置项可以参考 `parallel_speed_up.json <https://gitee.com/mindspore/mindspore/blob/master/config/parallel_speed_up.json>`_ 。
            当设置为None时，表示不启用。

            - **recompute_comm_overlap** (bool): 为 ``True`` 时表示开启反向重计算和通信掩盖。默认值： ``False`` 。
            - **matmul_grad_comm_overlap** (bool): 为 ``True`` 时表示开启反向Matmul和通信掩盖。默认值： ``False`` 。
            - **enable_task_opt** (bool): 为 ``True`` 时表示开启通信融合进行通信算子task数量优化。默认值： ``False`` 。
            - **enable_grad_comm_opt** (bool): 为 ``True`` 时表示开启梯度dx计算与数据并行梯度通信的掩盖，暂时不支持 `O2 <https://www.mindspore.cn/docs/zh-CN/master/api_python/mindspore/mindspore.JitConfig.html>`_ 编译模式下开启。默认值： ``False`` 。
            - **enable_opt_shard_comm_opt** (bool): 为 ``True`` 时表示开启正向计算与优化器并行的AllGather通信的掩盖，暂时不支持 `O2 <https://www.mindspore.cn/docs/zh-CN/master/api_python/mindspore/mindspore.JitConfig.html>`_ 编译模式下开启。默认值： ``False`` 。
            - **enable_concat_eliminate_opt** (bool): 为 ``True`` 时表示开启Concat消除优化，当前在开启细粒度双副本优化时有收益。默认值： ``False`` 。
            - **enable_begin_end_inline_opt** (bool): 为 ``True`` 时表示开启首尾micro_batch子图的内联，用于半自动并行子图模式，流水线并行场景，一般需要和其他通信计算掩盖优化一起使用。默认值： ``False`` 。
            - **compute_communicate_fusion_level** (int): 控制通算融合的级别。默认值：``0``。注：此功能需要配套Ascend Training Solution 24.0.RC2以上版本使用。

              - 0: 不启用通算融合。

              - 1: 仅对前向节点使能通算融合。

              - 2: 仅对反向节点使能通算融合。

              - 3: 对所有节点使能通算融合。
            - **dataset_broadcast_opt_level** (int): 数据集读取的优化级别， 目前只支持O0/O1模式，O2模式下不生效。默认值：``0``。

              - 0: 不启用数据集读取优化。

              - 1: 优化流水线并行中，Stage间的数据读取。

              - 2: 优化模型并行维度数据的读取。

              - 3: 同时优化场景1和2。
            - **bias_add_comm_swap** (bool): 为 ``True`` 时表示开启matmul-add结构下，通信算子与add算子执行顺序互换。当前仅支持bias为一维的情况。默认值： ``False`` 。
            - **enable_allreduce_slice_to_reducescatter** (bool): 为 ``True`` 时，表示开启allreduce优化。在batchmatmul模型并行引入allreduce的场景中，如果后续节点是配置了模型并行的stridedslice算子，在已识别可优化的模式中，将allreduce优化为reducescatter。典型的用在开启了groupwise alltoall的MoE模块。默认值： ``False`` 。
            - **enable_interleave_split_concat_branch** (bool): 为 ``True`` 时，表示针对带enable_interleave属性的split和concat算子形成的分支，开启通信计算并行优化。典型的使用场景为MoE模块并行场景，对输入数据进行split后，各切片数据进行MoE模块运算，再对分支结果进行concat，开启后各分支的MoE模块进行通信计算并行。默认值： ``False`` 。
            - **enable_interleave_parallel_branch** (bool): 为 ``True`` 时，表示针对可并行的分支，如果分支汇聚点带parallel_branch属性，开启通信计算并行优化。典型的使用场景为MoE模块带路由专家和共享专家分支的并行场景，开启后并行分支进行通信计算并行。默认值： ``False`` 。
          - **host_scheduling_max_threshold** (int): 控制静态小图（根图）执行时是否使用动态shape调度的最大阈值，默认阈值为0。如果静态根图节点个数小于最大阈值，则使用动态shape调度。大模型场景，该方式可以节约stream资源。如果静态根图节点个数大于最大阈值，则保持原有流程不变。
          - **hccl_watchdog** (bool): 开启一个线程监控集合通信故障。默认值： ``True`` 。

        - **gpu_config** (dict) - 设置GPU硬件平台专用的参数，默认不设置。

          - **conv_fprop_algo** (str): 指定cuDNN的卷积前向算法。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.device_context.gpu.op_tuning.conv_fprop_algo` 代替。

          - **conv_dgrad_algo** (str): 指定cuDNN的卷积输入数据的反向算法。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.device_context.gpu.op_tuning.conv_dgrad_algo` 代替。

          - **conv_wgrad_algo** (str): 指定cuDNN的卷积输入卷积核的反向算法。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.device_context.gpu.op_tuning.conv_wgrad_algo` 代替。

          - **conv_allow_tf32** (bool): 该标志表示是否开启卷积在cuDNN下的TF32张量核计算。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.device_context.gpu.op_precision.conv_allow_tf32` 代替。

          - **matmul_allow_tf32** (bool): 该标志表示是否开启矩阵乘在CUBLAS下的TF32张量核计算。此参数将在后续版本中废弃，请使用接口 :func:`mindspore.device_context.gpu.op_precision.matmul_allow_tf32` 代替。
        - **print_file_path** (str) - 此参数将在后续版本中废弃。
        - **env_config_path** (str) - 此参数将在后续版本中废弃。
        - **reserve_class_name_in_scope** (bool) - 此参数将在后续版本中废弃。
        - **check_bprop** (bool) - 表示是否检查反向传播节点，以确保反向传播节点输出的shape和数据类型与输入参数相同。默认值： ``False`` 。此参数将在后续版本中废弃。
        - **mode** (int) - 表示在GRAPH_MODE(0)或PYNATIVE_MODE(1)模式中运行，两种模式都支持所有后端。默认值： ``PYNATIVE_MODE`` 。
        - **enable_reduce_precision** (bool) - 表示是否开启降低精度计算。默认值： ``True`` 。设置为 ``True`` 时，不支持用户指定的精度，且精度将自动更改。设置为 ``False`` 时，如果未指定用例的精度，则会报错并退出。
        - **disable_format_transform** (bool) - 表示是否取消NCHW到NHWC的自动格式转换功能。当fp16的网络性能不如fp32的时，可以设置 `disable_format_transform` 为 ``True`` ，以尝试提高训练性能。默认值： ``False`` 。
        - **support_binary** (bool) - 是否支持在图形模式下运行.pyc或.so。如果要支持在图形模式下运行.so或.pyc，可将 `support_binary` 置为 ``True`` ，并运行一次.py文件，从而将接口源码保存到接口定义.py文件中，因此要保证该文件可写。然后将.py文件编译成.pyc或.so文件，即可在图模式下运行。当前，该配置选项仅支持单机模式。
        - **jit_syntax_level** (int) - 当通过GRAPH_MODE或者@jit装饰器触发图编译时，此选项用于设置JIT语法支持级别。
          其值必须为 ``STRICT`` 或 ``LAX`` ，默认值为 ``LAX`` 。全部级别都支持所有后端。

          - ``STRICT`` : 仅支持基础语法，且执行性能最佳。可用于MindIR导入导出。
          - ``LAX`` : 最大程度地兼容Python所有语法。执行性能可能会受影响，不是最佳。由于存在可能无法导出的语法，不能用于MindIR导入导出。

        - **debug_level** (int) - 设置调试过程的配置。其值必须为 ``RELEASE`` 或 ``DEBUG`` 。默认值： ``RELEASE`` 。

          - ``RELEASE`` : 正常场景下使用，一些调试信息会被丢弃以获取一个较好的编译性能。
          - ``DEBUG`` : 当错误发生时，用来调试，在编译过程中，更多的调试信息会被记录下来。

          此参数将在后续版本中废弃。
        - **jit_config** (dict) - 设置全局编译选项的配置，只在使用Cell或者jit装饰器定义的网络中生效，默认不设置。
          context设置全局jit config，而JitConfig设置局部网络的jit config，二者同时存在时，全局jit config不会覆盖局部网络的jit config。

          - **jit_level** (str): 用来控制编译优化级别。默认值为空，框架根据产品类别自动选择优化级别，Atlas训练产品为O2，其余产品均为O0。动态Shape场景须为O0/O1，不支持O2。其值范围如下：

            - O0: 除必要影响功能的优化外，其他优化均关闭，使用逐算子执行的执行方式。
            - O1: 使能常用优化和自动算子融合优化，使用逐算子执行的执行方式。
            - O2: 开启极致性能优化，使用下沉的执行方式。

          - **infer_boost** (str): 用来使能推理模式。默认值为“off”，表示关闭。其值范围如下：
        - **exec_order** (str) - 算子执行时的排序方法，GRAPH_MODE(0)下jit_level为O0或者O1时生效。不同的执行顺序会使得网络的执行内存和性能有所差异，当前仅支持两种排序方法：bfs和dfs，默认方法为bfs。

          - bfs：默认的排序方法，广度优先排序，具备较好的通信掩盖效果，执行性能相对较好。
          - dfs：可选择的排序方法，深度优先排序，性能相对bfs执行序较差，但内存占用较少，建议在其他执行序OOM的场景下尝试dfs。

    异常：
        - **ValueError** - 输入key不是上下文中的属性。
