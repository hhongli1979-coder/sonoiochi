#!/bin/bash
# ============================================================================

pid2s=$(ps -ef| grep pytest |grep -v grep | awk '{print $2}')
pid3s=$(ps -ef| grep pytest |grep -v grep | awk '{print $3}')


# 遍历第一个数组
for item1 in $pid2s; do
    # 遍历第二个数组
    for item2 in $pid3s; do
        # 比较两个数组中的元素
        if [[ "$item1" == "$item2" ]]; then
            echo "check memory peak pid: $item1"
            python host_memory_peak.py $item1
        fi
    done
done
