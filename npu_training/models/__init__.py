"""
模型导入配置
支持CPU和NPU版本的自动选择
"""

import os
import mindspore as ms

def get_device_type():
    """获取当前设备类型"""
    try:
        context = ms.get_context()
        device_target = context.get_context("device_target")
        return device_target.lower()
    except:
        return "cpu"

# 不进行自动导入，让用户根据需要手动导入
# 这样可以避免导入冲突和语法错误