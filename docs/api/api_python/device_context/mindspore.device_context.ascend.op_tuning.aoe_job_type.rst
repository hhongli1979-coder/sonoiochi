mindspore.device_context.ascend.op_tuning.aoe_job_type
======================================================

.. py:function:: mindspore.device_context.op_tuning.aoe_job_type(config="2")

    设置AOE工具专用的参数，默认不设置。
    如果您想了解更多详细信息，
    请查询 `AOE调优工具 <https://www.mindspore.cn/docs/zh-CN/master/model_train/optimize/aoe.html>`_ 了解。

    参数：
        - **config** (str，可选) - 选择调优类型。默认值： ``"2"`` 。

          - ``"1"``: 设置为子图调优。
          - ``"2"``: 设置为算子调优。