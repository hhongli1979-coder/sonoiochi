mindspore.dataset.Dataset.perf
==============================

.. py:method:: mindspore.dataset.Dataset.perf()

    运行数据集并输出统计信息，方便用户性能分析及问题定位。

    .. note::
        统计信息类似如下：
        >>>>>>>>>>>>>>> [Dataset Perf Test] 2023-03-14 00:48:21.712 epoch: 1, step: 62, ppid: 16768 >>>>>>>>>>>>>>>
        >  1. step time cost: 0.000180s
        >    1) avg time cost: 0.000192s, min step time: 0.000091s, max step time: 0.000362s
        >    2) step time analysis: {'(0.000091s, 0.000170s]': '52/61', '(0.000170s, 0.000183s]': '1/61', '(0.000183s, 0.000193s]': '1/61', '(0.000193s, 0.000194s]': '1/61', '(0.000194s, 0.000198s]': '1/61', '(0.000198s, 0.000206s]': '1/61', '(0.000206s, 0.000212s]': '1/61', '(0.000212s, 0.000222s]': '1/61', '(0.000222s, 0.000244s]': '1/61', '(0.000244s, 0.000362s]': '1/61'}
        >  2. cpu usage: (user=0.3%, system=0.0%)
        >  3. memory usage: (rss=284.687MB, vms=1295.144MB, shared=128.515MB)
        >  4. shapes: [(2, 22, 24), (1,)], types: [dtype('float64'), dtype('float64')]
        step time cost：当前step耗时

        avg time cost：所有step平均耗时（除去第一个step）

        min step time: 所有step最小耗时（除去第一个step）

        max step time: 所有step最大耗时（除去第一个step）

        step time analysis：所有step按耗时分段统计（除去第一个step）

        cpu usage：系统CPU占用率

        memory usage：当前数据处理进程内存占用率

        shapes：输出数据的shape列表

        types：输出数据的type列表
